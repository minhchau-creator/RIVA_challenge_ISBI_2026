"""TẦNG 1 · đánh giá ĐỊNH VỊ (class-agnostic) trên val, so nhiều file tế bào (toạ độ HÌNH HỌC) cùng lúc — dùng cho ablation tầng 1:
   RT-DETR thô -> + gộp Co-DINO -> + điểm xuất phát từ nhân -> + hiệu chỉnh tâm -> + TTA.
Chỉ số (dự đoán được đổi về toạ độ nhãn = hình học + b trước khi so với GT):
  - recall @15 px (Hungarian), median / mean / p95 độ lệch tâm, tỉ lệ |dx|,|dy| <= 2.6 px (IoU >= 0.95) và <= 5.3 px (IoU >= 0.9)
  - AP50-95 class-agnostic, box cố định --box (mặc định 100), cách tính kiểu COCO (101 điểm, ghép tham lam theo score)
--oracle: thay tâm của các detection khớp GT bằng tâm GT (giữ score) -> trần của phần định vị.

Chạy:  python src/t19_eval_loc.py --cells raw_rtdetr_x_p2.csv fused.csv cells.csv [--split val] [--oracle]
"""
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from config import WORK, OUT, MATCH_PX, EVAL_BOX, load_annotations, to_label
from geom import iou_fixed

THR = np.linspace(0.5, 0.95, 10)


def ap_agnostic(pred, gt, box):
    """pred: DataFrame image_filename, x, y, score (toạ độ nhãn); gt: image_filename, x, y -> (AP50-95, AP50, AP75)."""
    n_gt = len(gt)
    gt_by = {f: g[["x", "y"]].to_numpy() for f, g in gt.groupby("image_filename")}
    pred = pred.sort_values("score", ascending=False, kind="stable")
    tp = np.zeros((len(THR), len(pred)))
    used = {f: np.zeros((len(THR), len(v)), bool) for f, v in gt_by.items()}
    for r, (f, x, y) in enumerate(pred[["image_filename", "x", "y"]].itertuples(index=False)):
        G = gt_by.get(f)
        if G is None:
            continue
        iou = iou_fixed(G[:, 0] - x, G[:, 1] - y, box)
        for t, th in enumerate(THR):
            cand = np.where(~used[f][t] & (iou >= th), iou, -1)
            j = int(np.argmax(cand))
            if cand[j] >= 0:
                used[f][t, j] = True; tp[t, r] = 1
    aps = []
    for t in range(len(THR)):
        ctp = np.cumsum(tp[t]); rec = ctp / max(n_gt, 1); prec = ctp / np.arange(1, len(ctp) + 1)
        prec = np.maximum.accumulate(prec[::-1])[::-1]
        aps.append(np.mean([prec[rec >= q].max() if (rec >= q).any() else 0 for q in np.linspace(0, 1, 101)]))
    return float(np.mean(aps)), float(aps[0]), float(aps[5])


def evaluate(pred, gt, box, oracle=False):
    rows, errs, hit = [], [], 0
    gt_by = dict(tuple(gt.groupby("image_filename")))
    out = []
    for f, g in pred.groupby("image_filename"):
        if f not in gt_by:
            continue
        P = gt_by[f][["x", "y"]].to_numpy(); D = g[["x", "y"]].to_numpy().copy()
        d = np.linalg.norm(P[:, None] - D[None], axis=2)
        gi, di = linear_sum_assignment(np.where(d <= MATCH_PX, d, 1e6))
        ok = d[gi, di] <= MATCH_PX
        errs.append(D[di[ok]] - P[gi[ok]]); hit += ok.sum()
        if oracle:
            D[di[ok]] = P[gi[ok]]
        out.append(pd.DataFrame(dict(image_filename=f, x=D[:, 0], y=D[:, 1], score=g.score.to_numpy())))
    e = np.concatenate(errs); dist = np.hypot(e[:, 0], e[:, 1])
    ap, ap50, ap75 = ap_agnostic(pd.concat(out), gt, box)
    return dict(n_pred_per_img=len(pred) / max(1, pred.image_filename.nunique()), recall15=hit / len(gt),
                median_px=np.median(dist), mean_px=dist.mean(), p95_px=np.percentile(dist, 95),
                le2_6=np.mean((np.abs(e) <= 2.6).all(1)), le5_3=np.mean((np.abs(e) <= 5.3).all(1)),
                mean_dx=e[:, 0].mean(), mean_dy=e[:, 1].mean(), AP50_95=ap, AP50=ap50, AP75=ap75)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", required=True); ap.add_argument("--split", default="val")
    ap.add_argument("--box", type=float, default=EVAL_BOX); ap.add_argument("--oracle", action="store_true")
    a = ap.parse_args()
    ann = load_annotations(); gt = ann[ann.split == a.split][["image_filename", "x", "y"]]
    res = []
    for name in a.cells:
        c = pd.read_csv(WORK / name)
        c = c[c.image_filename.isin(set(gt.image_filename))].copy()
        sc = "score" if "score" in c else "det_score"
        lab = to_label(c[["x", "y"]].to_numpy())
        pred = pd.DataFrame(dict(image_filename=c.image_filename.to_numpy(), x=lab[:, 0], y=lab[:, 1], score=c[sc].to_numpy()))
        res.append(dict(file=name, **evaluate(pred, gt, a.box)))
        if a.oracle:
            res.append(dict(file=name + " [oracle tâm]", **evaluate(pred, gt, a.box, oracle=True)))
    tab = pd.DataFrame(res).set_index("file")
    d = OUT / "t19_eval_loc"; d.mkdir(parents=True, exist_ok=True)
    tab.to_csv(d / f"eval_{a.split}.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(tab.round(4).to_string())
    print("->", d / f"eval_{a.split}.csv")
