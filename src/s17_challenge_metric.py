"""BLOCK 17 — Chấm điểm bằng ĐÚNG bộ chấm chính thức của RIVA (thư mục riva_metrics/, sao chép nguyên bản từ
https://github.com/LIA-DiTella/RIVA-CCC-ISBI2026): COCO mAP@[0.50:0.95] qua torchmetrics, hộp tâm (x, y) và kích thước width x height, điểm = res["map"].
Dùng để thử nghiệm cục bộ trên tập val (có nhãn) mà không cần nộp file lên Kaggle.

Chạy:
  python src/s17_challenge_metric.py --pred outputs/pipeline_ver1/s12_postprocess/submission_gatv2.csv --gt val
  python src/s17_challenge_metric.py --pred a.csv b.csv --gt val --per_class     (so nhiều file, in thêm AP từng nhãn)
  python src/s17_challenge_metric.py --sweep --holdout_pred outputs/pipeline_ver1/s11_stage2/gatv2_holdout_pred.csv --gt val
        (quét tham số hậu xử lý: ngưỡng conf, số nhãn ứng viên mỗi detection, hệ số bù NILM, gộp detection trùng --dedup_px, số mũ của conf --det_pow/--cls_pow; in bảng sắp theo mAP)
  python src/s17_challenge_metric.py --decompose --holdout_pred outputs/pipeline_ver1/s11_stage2/gatv2_holdout_pred.csv --gt val --thr 0.001 --topk 3 --nilm_mult 1
        (điểm thật so với trần nếu phân loại hoàn hảo + độ lệch tâm của detector: cho biết mất điểm ở đâu)
  python src/s17_challenge_metric.py --sanity --gt val                              (điểm thay đổi thế nào khi lệch tâm, sai nhãn, ... trên GT giả lập)
Lưu ý quan trọng:
  - Bộ chấm lấy HỢP của các ảnh trong file dự đoán và file nhãn: ảnh thiếu dự đoán = bỏ sót (FN), ảnh thừa dự đoán = FP.
    Mặc định script chỉ giữ nhãn của những ảnh có trong file dự đoán (để thử trên một phần ảnh); thêm --strict để dùng đúng cách chấm chính thức (mọi ảnh của --gt).
  - Điểm chính thức = 'map' (trung bình mAP ở IoU 0.50 đến 0.95), không phải map_50 (dù docstring của họ ghi 0.50).
  - Nếu chạy ở nơi khác, đặt RIVA_METRICS_DIR trỏ tới thư mục chứa gói `metrics/`.
"""
import argparse
import itertools
import os
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

from config import ROOT, ANN_DIR, ID2CLASS, NUM_CLASSES

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(os.environ.get("RIVA_METRICS_DIR", ROOT / "riva_metrics")).expanduser()))
from metrics import RIVA3C_Tester          # noqa: E402  (bộ chấm chính thức)

GT_COLS = ["class", "x", "y", "width", "height", "image_filename"]


def load_gt(which):
    if which in ("val", "train", "all"):
        names = ["train", "val"] if which == "all" else [which]
        return pd.concat([pd.read_csv(ANN_DIR / f"{n}.csv") for n in names], ignore_index=True)[GT_COLS]
    return pd.read_csv(which)[GT_COLS]


def restrict_gt(gts, preds, strict):
    if strict:
        return gts
    keep = gts[gts.image_filename.isin(set(preds.image_filename))]
    if len(keep) < len(gts):
        print(f"   (chỉ chấm {keep.image_filename.nunique()}/{gts.image_filename.nunique()} ảnh có trong file dự đoán; thêm --strict để chấm đủ mọi ảnh của GT)")
    return keep


def official(preds, gts, per_class=False):
    res = RIVA3C_Tester.compute_mAP(preds, gts, class_metrics=per_class)
    out = {k: float(res[k]) for k in ("map", "map_50", "map_75", "mar_1", "mar_10", "mar_100")}
    if per_class:
        out["per_class"] = {int(c): float(v) for c, v in zip(res["classes"], res["map_per_class"])}
    return out


def print_scores(name, r, per_class):
    print(f"{name}: mAP@[.5:.95] = {r['map']:.4f}  | mAP50 {r['map_50']:.4f} | mAP75 {r['map_75']:.4f} | AR@100 {r['mar_100']:.4f}")
    if per_class and "per_class" in r:
        print("   AP từng nhãn (IoU .5:.95): " + ", ".join(f"{ID2CLASS[c]} {v:.3f}" for c, v in sorted(r["per_class"].items())))


def run_files(a):
    gts_all = load_gt(a.gt)
    for f in a.pred:
        preds = pd.read_csv(f)
        miss = [c for c in ["class", "conf", "x", "y", "width", "height", "image_filename"] if c not in preds.columns]
        if miss:
            print(f"{f}: thiếu cột {miss}"); continue
        print(f"\n{f}: {len(preds)} dự đoán, {preds.image_filename.nunique()} ảnh")
        gts = restrict_gt(gts_all, preds, a.strict)
        t0 = time.time(); r = official(preds, gts, a.per_class)
        print_scores("  ĐIỂM", r, a.per_class); print(f"   ({time.time() - t0:.0f}s)")


def dedup_by_distance(df, px):
    """Gộp detection trùng: trong mỗi ảnh, giữ điểm có det_score cao nhất và bỏ mọi điểm khác cách nó <= px (bất kể nhãn)."""
    if px <= 0:
        return df
    keep = []
    for f, g in df.groupby("image_filename"):
        g = g.sort_values("det_score", ascending=False)
        xy = g[["x", "y"]].to_numpy(); alive = np.ones(len(g), bool)
        for i in range(len(g)):
            if alive[i]:
                keep.append(g.index[i]); alive &= np.linalg.norm(xy - xy[i], axis=1) > px
    return df.loc[keep]


def run_sweep(a):
    from s12_postprocess import logits_to_predictions, to_submission
    df = pd.read_csv(a.holdout_pred)
    df = df[df.gt_added == 0]
    gts = restrict_gt(load_gt(a.gt), df, a.strict)
    rows = []
    extra = a.extra_col if (a.extra_col and a.extra_col in df.columns) else None
    lab_pows = a.lab_pow if extra else [0.0]
    grid = list(itertools.product(a.thr, a.topk, a.nilm_mult, a.dedup_px, a.det_pow, a.cls_pow, lab_pows, a.box_size))
    print(f"{len(df)} detection, {df.image_filename.nunique()} ảnh, {len(grid)} tổ hợp tham số")
    for thr, topk, nm, dd, dp, cp, lp, bs in grid:
        t0 = time.time()
        sub = to_submission(logits_to_predictions(dedup_by_distance(df, dd), nm, thr, topk, dp, cp, extra_col=extra, extra_pow=lp), bs)
        r = official(sub, gts)
        rows.append(dict(thr=thr, topk=topk, nilm_mult=nm, dedup_px=dd, det_pow=dp, cls_pow=cp, lab_pow=lp, box=bs, số_dự_đoán=len(sub), mAP=r["map"], mAP50=r["map_50"], mAP75=r["map_75"], AR100=r["mar_100"]))
        print(f"  thr={thr:<6} topk={topk} nilm={nm:<3} dedup={dd:<3} det_pow={dp:<4} cls_pow={cp:<4} lab_pow={lp:<4} box={bs:<6} -> {len(sub):7d} dự đoán | mAP {r['map']:.4f} | mAP50 {r['map_50']:.4f} | mAP75 {r['map_75']:.4f} ({time.time() - t0:.0f}s)")
    out = pd.DataFrame(rows).sort_values("mAP", ascending=False)
    print("\nXẾP HẠNG:\n" + out.round(4).to_string(index=False))
    d = Path(os.environ.get("RIVA_OUT", ROOT / "outputs/pipeline_ver1")) / "s17_metric"; d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / "sweep.csv", index=False); print("Đã lưu", d / "sweep.csv")


def run_decompose(a):
    """Điểm thật so với 'nếu phân loại hoàn hảo' và thống kê độ lệch tâm: cho biết mất điểm ở phát hiện/vị trí hay ở phân loại."""
    from scipy.optimize import linear_sum_assignment
    from s12_postprocess import logits_to_predictions, to_submission
    df = pd.read_csv(a.holdout_pred); df = df[df.gt_added == 0]
    gts = restrict_gt(load_gt(a.gt), df, a.strict)
    # 1) điểm thật
    real = to_submission(logits_to_predictions(df, a.nilm_mult[-1], a.thr[0], a.topk[-1]))
    r = official(real, gts, per_class=True)
    print(f"\n[1] ĐIỂM THẬT (thr={a.thr[0]}, topk={a.topk[-1]}, nilm_mult={a.nilm_mult[-1]}): mAP@[.5:.95] {r['map']:.4f} | mAP50 {r['map_50']:.4f} | mAP75 {r['map_75']:.4f}")
    print("    AP từng nhãn: " + ", ".join(f"{ID2CLASS[c]} {v:.3f}" for c, v in sorted(r["per_class"].items())))
    # 2) trần nếu phân loại hoàn hảo: detection khớp GT (y_label >= 0) được gán đúng nhãn, conf = det_score
    orc = df.copy()
    pred_cls = logits_to_predictions(orc, a.nilm_mult[-1], 0.0, 1).set_index(["image_filename", "x", "y"])["class"]
    orc["class"] = orc["y_label"].where(orc["y_label"] >= 0, orc.set_index(["image_filename", "x", "y"]).index.map(pred_cls.to_dict()))
    orc["conf"] = orc["det_score"]
    ro = official(orc[["image_filename", "x", "y", "class", "conf"]].assign(width=100, height=100), gts)
    print(f"[2] TRẦN NẾU PHÂN LOẠI HOÀN HẢO (giữ nguyên vị trí và det_score của detector): mAP@[.5:.95] {ro['map']:.4f} | mAP50 {ro['map_50']:.4f} | mAP75 {ro['map_75']:.4f}")
    print(f"    -> mất {ro['map'] - r['map']:.4f} điểm do phân loại; phần còn lại ({1 - ro['map']:.4f}) do phát hiện và độ chính xác vị trí")
    # 3) độ lệch tâm của detection khớp với GT (khớp một-một, <= 25 px)
    d_all = []
    for f, g in gts.groupby("image_filename"):
        p = df[df.image_filename == f]
        if len(p) == 0: continue
        D = np.linalg.norm(g[["x", "y"]].to_numpy()[:, None] - p[["x", "y"]].to_numpy()[None], axis=2)
        gi, pi = linear_sum_assignment(np.where(D <= 25, D, 1e6))
        d_all += [D[i, j] for i, j in zip(gi, pi) if D[i, j] <= 25]
    d_all = np.array(d_all)
    print(f"[3] ĐỘ LỆCH TÂM của {len(d_all)}/{len(gts)} hộp GT có detection trong 25 px: trung vị {np.median(d_all):.1f}px, p90 {np.percentile(d_all, 90):.1f}px | "
          + ", ".join(f"<={t}px: {100 * (d_all <= t).mean():.0f}%" for t in (2, 5, 10, 15)))
    print("    (tham khảo mục 'sanity': lệch tâm ngẫu nhiên σ=5px làm mAP@[.5:.95] còn khoảng 0,70 khi nhãn hoàn hảo)")


def run_sanity(a):
    g = load_gt(a.gt).copy()
    rng = np.random.default_rng(0)
    base = g.assign(conf=1.0)
    print(f"GT: {len(g)} hộp, {g.image_filename.nunique()} ảnh (kích thước hộp {sorted(set(g.width.astype(int)))}). Mọi hàng là dự đoán giả lập từ GT:")
    rows = [("hoàn hảo", base)]
    for s in (1, 2, 3, 5, 8, 12, 16, 25):
        d = base.copy(); d["x"] += rng.normal(0, s, len(d)); d["y"] += rng.normal(0, s, len(d)); rows.append((f"lệch tâm ngẫu nhiên σ={s}px", d))
    for p in (0.1, 0.3, 0.6):
        d = base.copy(); flip = rng.random(len(d)) < p
        d.loc[flip, "class"] = (d.loc[flip, "class"] + rng.integers(1, NUM_CLASSES, flip.sum())) % NUM_CLASSES; rows.append((f"sai nhãn {int(p * 100)}% (vị trí đúng)", d))
    d = pd.concat([base.assign(conf=0.9)] + [base.assign(**{"class": (base["class"] + k) % NUM_CLASSES, "conf": 0.1}) for k in range(1, NUM_CLASSES)], ignore_index=True)
    rows.append(("mỗi hộp xuất đủ 8 nhãn (đúng conf .9, 7 nhãn sai conf .1)", d))
    junk = pd.DataFrame({"image_filename": np.repeat(g.image_filename.unique(), 150), "x": rng.uniform(0, 1024, 150 * g.image_filename.nunique()),
                         "y": rng.uniform(0, 1024, 150 * g.image_filename.nunique()), "width": 100, "height": 100,
                         "class": rng.integers(0, NUM_CLASSES, 150 * g.image_filename.nunique()), "conf": rng.uniform(0, 0.05, 150 * g.image_filename.nunique())})
    rows.append(("hoàn hảo + 150 hộp rác conf thấp mỗi ảnh", pd.concat([base, junk], ignore_index=True)))
    rows.append(("hoàn hảo + 150 hộp rác conf CAO hơn hộp đúng mỗi ảnh", pd.concat([base, junk.assign(conf=rng.uniform(1.001, 2.0, len(junk)))], ignore_index=True)))
    half = base.sample(frac=0.5, random_state=0); rows.append(("chỉ phát hiện đúng 50% hộp", half))
    for name, p in rows:
        t0 = time.time(); r = official(p, g)
        print(f"  {name:62s} mAP@[.5:.95] {r['map']:.3f} | mAP50 {r['map_50']:.3f} | mAP75 {r['map_75']:.3f}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="*", default=[], help="một hoặc nhiều file dự đoán (định dạng nộp bài)")
    ap.add_argument("--gt", default="val", help="val | train | all | đường dẫn csv nhãn")
    ap.add_argument("--per_class", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--holdout_pred", default="")
    ap.add_argument("--thr", type=float, nargs="+", default=[0.001, 0.01])
    ap.add_argument("--topk", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--nilm_mult", type=float, nargs="+", default=[1.0, 4.0])
    ap.add_argument("--dedup_px", type=float, nargs="+", default=[0.0], help="gộp detection trùng trong bán kính này (px); 0 = tắt")
    ap.add_argument("--det_pow", type=float, nargs="+", default=[1.0], help="conf = det_score^det_pow * p(lớp)^cls_pow")
    ap.add_argument("--cls_pow", type=float, nargs="+", default=[1.0])
    ap.add_argument("--box_size", type=float, nargs="+", default=[100.0], help="cạnh hộp xuất ra (px); nhãn là 100, thử 101.5")
    ap.add_argument("--extra_col", default="", help="tên cột hệ số nhân thêm vào conf, ví dụ p_lab (file dự đoán của s20 có cột này)")
    ap.add_argument("--lab_pow", type=float, nargs="+", default=[1.0], help="số mũ của --extra_col")
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--decompose", action="store_true", help="cần --holdout_pred: điểm thật, trần nếu phân loại hoàn hảo, độ lệch tâm (dùng giá trị CUỐI của --topk/--nilm_mult và giá trị ĐẦU của --thr)")
    a = ap.parse_args()
    if a.sanity:
        run_sanity(a)
    elif a.decompose:
        run_decompose(a)
    elif a.sweep:
        run_sweep(a)
    elif a.pred:
        run_files(a)
    else:
        ap.print_help()
