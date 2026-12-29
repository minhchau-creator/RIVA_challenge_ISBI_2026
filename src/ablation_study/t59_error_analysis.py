"""PHÂN TÍCH LỖI trên val: tế bào bị sót thuộc nhãn nào, vì sao; mAP mất ở đâu (vị trí / bỏ sót / sai lớp / nền), lớp nào kéo mAP xuống.
Một hệ thống = các điểm phát hiện (nút tầng 1, file pred tầng 4) + xác suất lớp (tầng 4, hoặc LoRA với --lora).
Ghép detection <-> GT: Hungarian một-một trong từng ảnh, khoảng cách <= --radius px (toạ độ hình học).

Bảng 1  phát hiện theo nhãn: recall, số bị sót, lý do sót (không có detection nào gần / detection gần đã bị GT khác lấy / sát mép ảnh),
        sai số tâm, tỉ lệ đạt IoU >= 0.5 / 0.75 / 0.95 (box 100: d <= 33.3 / 14.3 / 2.56 px), det_score của tế bào đúng.
Bảng 2  AP theo lớp (bộ chấm chính thức) + 2 mức trần:  ORACLE-LỚP = giữ nguyên vị trí + det_score, nhãn = nhãn GT đã ghép
        (chỉ còn lỗi bỏ sót + vị trí + xếp hạng det_score);  thêm top-1 / top-3 đúng trên tế bào phát hiện được.
Bảng 3  nguồn lỗi của từng lớp (kiểu TIDE): trong n_gt dòng conf cao nhất của lớp c: đúng / sai lớp (GT thật là lớp nào) /
        trùng (gần GT nhưng không được ghép) / nền (không gần GT nào).
Bảng 4  ma trận nhầm lẫn top-1 trên tế bào phát hiện được.
Tóm tắt  mAP thật | AP không phân lớp | mAP oracle-lớp  -> phần mất do phân loại = oracle - thật.

Chạy:  python src/ablation_study/t59_error_analysis.py --name rtdetr_lora --preds CN_s0 --lora
       python src/ablation_study/t59_error_analysis.py --name v3_frozen --preds C_s0 C_s1 C_s2
Kết quả: <RIVA3_OUT>/t59_errors/<tên>_{summary.json, det_by_class.csv, ap_by_class.csv, error_sources.csv, confusion.csv}
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # module của pipeline 3
from config import OUT, ANN_DIR, CLASSES, S, MAX_DET_PER_CLASS, to_geom, to_label
from t51_submit import load_probs, lora_mix, make_rows, official_map, dedup_class

N = len(CLASSES)
IOU_D = {0.5: 100 / 3, 0.75: 100 / 7, 0.95: 100 * 0.05 / 1.95}          # IoU box cố định = (100 - d) / (100 + d)


def match(det_xy, gt_xy, r):
    """Hungarian một-một, khoảng cách <= r. Trả gt_of_det (-1 nếu không ghép), det_of_gt, khoảng cách tới detection gần nhất của mỗi GT."""
    gd, dg = -np.ones(len(det_xy), int), -np.ones(len(gt_xy), int)
    near = np.full(len(gt_xy), np.inf)
    if len(det_xy) and len(gt_xy):
        d = np.linalg.norm(gt_xy[:, None] - det_xy[None], axis=2)
        near = d.min(1)
        gi, di = linear_sum_assignment(np.where(d <= r, d, 1e6))
        ok = d[gi, di] <= r
        dg[gi[ok]] = di[ok]; gd[di[ok]] = gi[ok]
    return gd, dg, near


def class_ap(sub, G):
    return {c: (official_map(sub[sub["class"] == c], G[G["class"] == c]) if (G["class"] == c).any() else None) for c in range(N)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--preds", nargs="+", required=True); ap.add_argument("--lora", action="store_true")
    ap.add_argument("--radius", type=float, default=15.0); ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=1.25); ap.add_argument("--dedup", type=float, default=8.0)
    ap.add_argument("--edge", type=float, default=20.0, help="GT cách mép ảnh <= px này coi là 'sát mép'")
    a = ap.parse_args()
    base, P = load_probs(a.preds)
    if a.lora:
        P = lora_mix(base, P, 1.0)
    v = (base.split == "val").to_numpy()
    b, P = base[v].reset_index(drop=True), P[v]
    gts = pd.read_csv(ANN_DIR / "val.csv"); gts = gts[gts.image_filename.isin(set(b.image_filename))].reset_index(drop=True)
    gxy = to_geom(gts[["x", "y"]].to_numpy()); gcls = gts["class"].to_numpy()
    dxy = b[["x", "y"]].to_numpy(); s = b.det_score.to_numpy()

    gt_of_det = -np.ones(len(b), int); det_of_gt = -np.ones(len(gts), int); near = np.full(len(gts), np.inf)
    taken = np.zeros(len(gts), bool)                                       # có detection trong bán kính nhưng bị GT khác lấy
    di_img = b.groupby("image_filename").indices; gi_img = gts.groupby("image_filename").indices
    for f, gi in gi_img.items():
        di = di_img.get(f, np.array([], int))
        gd, dg, nr = match(dxy[di], gxy[gi], a.radius)
        gt_of_det[di[gd >= 0]] = gi[gd[gd >= 0]]; det_of_gt[gi[dg >= 0]] = di[dg[dg >= 0]]; near[gi] = nr
    miss = det_of_gt < 0
    taken = miss & (near <= a.radius)
    edge = np.minimum.reduce([gxy[:, 0], gxy[:, 1], S - gxy[:, 0], S - gxy[:, 1]]) <= a.edge
    dist = np.where(~miss, np.linalg.norm(gxy - dxy[np.clip(det_of_gt, 0, None)], axis=1), np.nan)

    # ---- Bảng 1: phát hiện theo nhãn
    t1 = []
    for c in list(range(N)) + [None]:
        m = (gcls == c) if c is not None else np.ones(len(gts), bool)
        hit = m & ~miss; dd = dist[hit]
        t1.append(dict(cls=CLASSES[c] if c is not None else "TỔNG", n_gt=int(m.sum()), detected=int(hit.sum()), recall=hit.sum() / max(m.sum(), 1),
                       missed=int((m & miss).sum()), miss_no_det_near=int((m & miss & ~taken).sum()), miss_taken_by_other=int((m & taken).sum()),
                       miss_at_edge=int((m & miss & edge).sum()), median_dist_px=float(np.median(dd)) if len(dd) else np.nan,
                       **{f"iou>={k}": float(np.mean(dd <= d)) if len(dd) else np.nan for k, d in IOU_D.items()},
                       median_det_score=float(np.median(s[det_of_gt[hit]])) if hit.any() else np.nan))
    t1 = pd.DataFrame(t1)
    n_fp = int((gt_of_det < 0).sum())

    # ---- dòng nộp bài (thật) + oracle-lớp
    G = gts[["image_filename", "x", "y", "width", "height", "class"]]
    sub = make_rows(b, P, a.topk, a.alpha, 100.0, 0.0, a.dedup)
    real, real_c = official_map(sub, G), class_ap(sub, G)
    Po = P.copy(); hit_d = gt_of_det >= 0
    Po[hit_d] = 0; Po[hit_d, gcls[gt_of_det[hit_d]]] = 1                   # nhãn GT cho detection đã ghép; detection nền giữ xác suất model
    sub_o = make_rows(b, Po, 1, a.alpha, 100.0, 0.0, a.dedup)
    orac, orac_c = official_map(sub_o, G), class_ap(sub_o, G)
    lab = to_label(dxy)                                                    # không phân lớp: mỗi detection 1 dòng, conf = det_score
    ag = pd.DataFrame(dict(image_filename=b.image_filename, x=lab[:, 0], y=lab[:, 1], width=100.0, height=100.0, conf=s, **{"class": 0}))
    ag = dedup_class(ag, a.dedup).sort_values("conf", ascending=False).groupby("image_filename").head(MAX_DET_PER_CLASS * N)
    agn = official_map(ag, G.assign(**{"class": 0}))

    # ---- Bảng 2: AP theo lớp
    top = np.argsort(-P, 1)
    t2 = []
    for c in range(N):
        m = hit_d & (gcls[np.clip(gt_of_det, 0, None)] == c)
        t2.append(dict(cls=CLASSES[c], n_gt=int((gcls == c).sum()), recall_det=float(t1.recall[c]),
                       top1_acc=float(np.mean(top[m, 0] == c)) if m.any() else np.nan,
                       top3_acc=float(np.mean((top[m, :3] == c).any(1))) if m.any() else np.nan,
                       AP50_95=real_c[c]["map"] if real_c[c] else np.nan, AP50=real_c[c]["map_50"] if real_c[c] else np.nan,
                       AP75=real_c[c]["map_75"] if real_c[c] else np.nan,
                       AP50_95_oracle_cls=orac_c[c]["map"] if orac_c[c] else np.nan))
    t2 = pd.DataFrame(t2); t2["lost_by_classification"] = t2.AP50_95_oracle_cls - t2.AP50_95

    # ---- Bảng 3: nguồn lỗi trong n_gt dòng conf cao nhất của mỗi lớp (dòng = (detection, lớp) như khi nộp, chưa dedup)
    conf = np.clip(s, 1e-6, 1)[:, None] ** a.alpha * P
    near_gt = np.zeros(len(b), bool)
    for f, di in di_img.items():
        gi = gi_img.get(f)
        if gi is not None and len(di):
            near_gt[di] = cKDTree(gxy[gi]).query(dxy[di])[0] <= a.radius
    t3 = []
    for c in range(N):
        n = int((gcls == c).sum())
        if not n:
            continue
        cand = np.flatnonzero((top[:, :a.topk] == c).any(1))
        sel = cand[np.argsort(-conf[cand, c])][:n]
        g = gt_of_det[sel]; tc = np.where(g >= 0, gcls[np.clip(g, 0, None)], -1)
        wrong = tc[(g >= 0) & (tc != c)]
        cnt = np.bincount(wrong, minlength=N)
        t3.append(dict(cls=CLASSES[c], n_gt=n, rows=len(sel), correct=int(((g >= 0) & (tc == c)).sum()), wrong_class=int(len(wrong)),
                       duplicate_near_gt=int(((g < 0) & near_gt[sel]).sum()), background=int(((g < 0) & ~near_gt[sel]).sum()),
                       top_confusions=", ".join(f"{CLASSES[k]} {cnt[k]}" for k in np.argsort(-cnt)[:3] if cnt[k])))
    t3 = pd.DataFrame(t3)

    # ---- Bảng 4: ma trận nhầm lẫn top-1
    cm = np.zeros((N, N), int); np.add.at(cm, (gcls[gt_of_det[hit_d]], top[hit_d, 0]), 1)
    cm = pd.DataFrame(cm, index=[f"GT {c}" for c in CLASSES], columns=CLASSES)

    summ = dict(name=a.name, preds=a.preds, lora=a.lora, radius=a.radius, n_images=int(b.image_filename.nunique()), n_gt=int(len(gts)),
                n_det=int(len(b)), n_det_unmatched=n_fp, mAP=real, AP_class_agnostic=agn, mAP_oracle_cls=orac,
                lost_by_classification=orac["map"] - real["map"])
    d = OUT / "t59_errors"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{a.name}_summary.json").write_text(json.dumps(summ, indent=1))
    for k, t in (("det_by_class", t1), ("ap_by_class", t2), ("error_sources", t3)):
        t.to_csv(d / f"{a.name}_{k}.csv", index=False, float_format="%.4f")
    cm.to_csv(d / f"{a.name}_confusion.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(f"== {a.name}: val {summ['n_images']} ảnh, {len(gts)} GT, {len(b)} detection ({n_fp} không ghép được GT), bán kính {a.radius} px ==")
    print(f"mAP50-95 thật {real['map']:.4f} (mAP50 {real['map_50']:.4f}) | AP KHÔNG phân lớp {agn['map']:.4f} (AP50 {agn['map_50']:.4f}) | "
          f"mAP ORACLE-LỚP {orac['map']:.4f} (mAP50 {orac['map_50']:.4f}) -> mất do phân loại {orac['map'] - real['map']:.4f}")
    print("\n[1] PHÁT HIỆN theo nhãn\n" + t1.round(3).to_string(index=False))
    print("\n[2] AP theo lớp (thật vs oracle-lớp)\n" + t2.round(3).to_string(index=False))
    print("\n[3] NGUỒN LỖI trong n_gt dòng conf cao nhất của từng lớp\n" + t3.to_string(index=False))
    print("\n[4] MA TRẬN NHẦM LẪN top-1 (hàng = GT, cột = dự đoán)\n" + cm.to_string())
    print("->", d)
