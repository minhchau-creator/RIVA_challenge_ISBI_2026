"""TẦNG 5 · gộp 2 bộ DỰ ĐOÁN (pipeline v3 và một model 8 lớp khác, ví dụ YOLO RIVA + CRIC + APC) ở mức từng dòng, chọn w trên val.
- Dòng của v3: top-k nhãn mỗi tế bào, conf = det^α · p (như t51). Dòng của model phụ: mỗi box 1 dòng, conf = score (từ t52).
- Trong mỗi (ảnh, lớp): ghép một-một (Hungarian) các điểm cách nhau <= --radius px.
    cặp ghép được:  conf = (1 - w) · conf_v3 + w · conf_phụ, vị trí = trung bình có trọng số theo conf
    chỉ một bên:    conf = (1 - w) · conf_v3   hoặc   w · conf_phụ
  -> w = 0: đúng bằng v3; w = 1: đúng bằng model phụ.
- Mỗi (ảnh, lớp) giữ 100 dòng conf cao nhất; toạ độ NHÃN, box S x S, không cắt ở mép; ghi kèm cột id.

Chạy:  python src/ablation_study/t53_fuse_dets.py --preds C_s0 C_s1 C_s2 --aux yolov26_riva_cric_apc --w 0 0.25 0.5 0.6 0.75 0.9 1
Kết quả: <RIVA3_OUT>/t53_fuse/{sweep.csv, best.json, results_val.csv, results_test_prelim.csv, results_final.csv}
"""
import argparse
import itertools
import json
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from config import WORK, OUT, ANN_DIR, MAX_DET_PER_CLASS, FUSE_PX, images_of, to_label, to_geom
from t51_submit import load_probs, make_rows, official_map, dedup_class, lora_mix

warnings.filterwarnings("ignore")


def aux_rows(name, images, box):
    r = pd.read_csv(WORK / f"raw_{name}.csv")
    r = r[r.image_filename.isin(images)]
    lab = to_label(r[["x", "y"]].to_numpy())
    return pd.DataFrame(dict(image_filename=r.image_filename.to_numpy(), x=lab[:, 0], y=lab[:, 1], width=float(box), height=float(box),
                             conf=r.score.to_numpy(), **{"class": r["class"].to_numpy().astype(int)}))


def fuse(A, B, w, radius, dedup=0.0):
    """A, B: DataFrame dòng nộp bài (toạ độ nhãn). Trả DataFrame đã gộp."""
    out = []
    gb = {k: g for k, g in B.groupby(["image_filename", "class"])}
    keys = set(gb) | {k for k, _ in A.groupby(["image_filename", "class"])}
    ga = {k: g for k, g in A.groupby(["image_filename", "class"])}
    for k in keys:
        a = ga.get(k); b = gb.get(k)
        if a is None or b is None:
            g = (a if b is None else b).copy(); g["conf"] *= (1 - w) if b is None else w
            out.append(g); continue
        pa, pb = a[["x", "y"]].to_numpy(), b[["x", "y"]].to_numpy(); ca, cb = a.conf.to_numpy(), b.conf.to_numpy()
        d = np.linalg.norm(pa[:, None] - pb[None], axis=2)
        ia, ib = linear_sum_assignment(np.where(d <= radius, d, 1e6))
        ok = d[ia, ib] <= radius; ia, ib = ia[ok], ib[ok]
        wa, wb = (1 - w) * ca[ia], w * cb[ib]
        xy = (pa[ia] * wa[:, None] + pb[ib] * wb[:, None]) / np.maximum(wa + wb, 1e-12)[:, None]
        m = pd.DataFrame(dict(image_filename=k[0], x=xy[:, 0], y=xy[:, 1], width=a.width.iloc[0], height=a.height.iloc[0], conf=wa + wb, **{"class": k[1]}))
        ra = a.drop(a.index[ia]).copy(); ra["conf"] *= (1 - w)
        rb = b.drop(b.index[ib]).copy(); rb["conf"] *= w
        out += [m, ra, rb]
    df = pd.concat(out, ignore_index=True)
    df = dedup_class(df[df.conf > 0].sort_values("conf", ascending=False, kind="stable"), dedup)
    return df.groupby(["image_filename", "class"], sort=False).head(MAX_DET_PER_CLASS).reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", default=[], help="pred_<tên>.csv của tầng 4 (bên A); bỏ trống nếu dùng --base_raw")
    ap.add_argument("--base_raw", default="", help="dùng raw_<tên>.csv làm bên A thay cho v3 (gộp 2 model phụ với nhau)")
    ap.add_argument("--save_raw", default="", help="lưu kết quả gộp (val + test + final) thành raw_<tên>.csv để gộp tiếp tầng sau")
    ap.add_argument("--aux", required=True)
    ap.add_argument("--lora_w", type=float, default=0.0, help="(c2) trọng số xác suất LoRA trong v3 (cần pred có cột plora_*)")
    ap.add_argument("--topk", type=int, default=3); ap.add_argument("--alpha", type=float, default=1.25); ap.add_argument("--box", type=float, default=100)
    ap.add_argument("--gamma", type=float, default=0.0, help="số mũ p_lab (lấy từ best.json của t51)")
    ap.add_argument("--dedup", type=float, nargs="+", default=[0.0], help="bán kính gộp trùng cùng lớp (px), áp cho v3 trước khi gộp và cho kết quả sau khi gộp")
    ap.add_argument("--w", type=float, nargs="+", default=[0, 0.25, 0.5, 0.6, 0.75, 0.9, 1]); ap.add_argument("--radius", type=float, default=FUSE_PX)
    a = ap.parse_args()
    assert a.preds or a.base_raw, "cần --preds hoặc --base_raw"
    if a.base_raw:
        A_split = lambda names, dd: dedup_class(aux_rows(a.base_raw, names, a.box), dd)
    else:
        base, P = load_probs(a.preds)
        P = lora_mix(base, P, a.lora_w)                                  # (c2) trộn xác suất LoRA trước khi gộp với model ngoài

        def A_split(names, dd):
            m = base.image_filename.isin(names).to_numpy()
            return make_rows(base[m].reset_index(drop=True), P[m], a.topk, a.alpha, a.box, a.gamma, dd)
    val_names = set(images_of("val"))
    A_vals = {dd: A_split(val_names, dd) for dd in a.dedup}
    A_val = A_vals[a.dedup[0]]
    B_val = aux_rows(a.aux, set(A_val.image_filename), a.box)
    gts = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]
    gts = gts[gts.image_filename.isin(set(A_val.image_filename))]
    rows = []
    for w, dd in itertools.product(a.w, a.dedup):
        t0 = time.time(); r = official_map(fuse(A_vals[dd], B_val, w, a.radius, dd), gts)
        rows.append(dict(w=w, dedup=dd, **r)); print(f"w = {w:.2f} dedup = {dd}: mAP {r['map']:.4f} | mAP50 {r['map_50']:.4f} | mAP75 {r['map_75']:.4f} ({time.time() - t0:.0f}s)")
    sw = pd.DataFrame(rows).sort_values("map", ascending=False)
    d = OUT / "t53_fuse"; d.mkdir(parents=True, exist_ok=True); sw.to_csv(d / "sweep.csv", index=False)
    w = float(sw.w.iloc[0]); dd = float(sw.dedup.iloc[0])
    best = dict(preds=a.preds, base_raw=a.base_raw, aux=a.aux, topk=a.topk, alpha=a.alpha, box=a.box, gamma=a.gamma, w=w, dedup=dd, radius=a.radius, val_map=float(sw["map"].iloc[0]))
    (d / "best.json").write_text(json.dumps(best, indent=1)); print("-> tốt nhất:", best)
    rv = fuse(A_vals[dd], B_val, w, a.radius, dd); rv.to_csv(d / "results_val.csv", index=False)
    saved = [rv]
    for tag, split in (("test_prelim", "test"), ("final", "final")):
        names = set(images_of(split))
        A = A_split(names, dd)
        if len(A) == 0:
            continue
        res = fuse(A, aux_rows(a.aux, names, a.box), w, a.radius, dd)
        saved.append(res.copy())
        res.insert(0, "id", np.arange(len(res)))
        res.to_csv(d / f"results_{tag}.csv", index=False)
        print(f"   {tag}: {res.image_filename.nunique()} ảnh, {len(res)} dòng -> results_{tag}.csv")
    if a.save_raw:                                                        # toạ độ nhãn -> hình học, score = conf đã gộp
        allr = pd.concat(saved, ignore_index=True); g = to_geom(allr[["x", "y"]].to_numpy())
        pd.DataFrame(dict(image_filename=allr.image_filename, x=g[:, 0], y=g[:, 1], score=allr.conf, **{"class": allr["class"]})) \
            .to_csv(WORK / f"raw_{a.save_raw}.csv", index=False, float_format="%.6f")
        print(f"-> raw_{a.save_raw}.csv ({len(allr)} dòng) để gộp tiếp")
    print("->", d)
