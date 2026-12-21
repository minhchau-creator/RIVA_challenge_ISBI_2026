"""TẦNG 1 · bước 8 — Ghép tế bào của tầng 1 với GT (Hungarian, <= 15 px) + chia 5 fold theo SLIDE -> danh sách nút cho tầng 2–4.
- So khớp trong toạ độ HÌNH HỌC (GT đã trừ b).
- Detection khớp -> nhãn của GT; không khớp -> y = -1. GT bị sót được THÊM vào (source = 'gt_added', chỉ dùng khi train).
- Fold: train chính thức chia 5 fold theo slide (StratifiedGroupKFold, stratify theo nhãn tế bào); val chính thức = hold-out (fold = -1);
  ảnh không có nhãn (test / final) -> fold = -2.

Chạy:  python src/stage1/t18_match_nodes.py --cells cells.csv
Kết quả: <RIVA3_WORK>/nodes.csv : node_id, image_filename, split, fold, x, y, det_score, y_label, source, match_dist
         <RIVA3_OUT>/t18_match/summary.csv (recall theo nhãn, train và val)
"""
# THƯ VIỆN
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import StratifiedGroupKFold

from config import WORK, OUT, N_FOLDS, SEED, MATCH_PX, CLASSES, load_annotations, slide_of, to_geom


# Chia 5 fold theo slide, các tỉ lệ lớp giữa các fold gần giống nhau.
def assign_folds(ann):
    import json, os
    if os.environ.get("RIVA_FOLD_MAP"):                                     # ép cách chia cố định (vd folds_sklearn161.json = cách chia của Kaggle, sklearn 1.6.1)
        fm = json.load(open(os.environ["RIVA_FOLD_MAP"])); fold_of = {n: int(fm[n]) for n in ann[ann.split == "train"].image_filename.unique()}
        fold_of.update({n: -1 for n in ann[ann.split == "val"].image_filename.unique()})
        return fold_of
    tr = ann[ann.split == "train"].reset_index(drop=True)
    skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_of = {}
    for f, (_, te) in enumerate(skf.split(tr, tr.class_name, groups=tr.image_filename.map(slide_of))):
        for name in tr.image_filename.iloc[te].unique():
            fold_of[name] = f
    for name in ann[ann.split == "val"].image_filename.unique():
        fold_of[name] = -1
    return fold_of


# Ghép một-một điểm phát hiện với nhãn (cách nhau tối đa 15 px).
def match_image(P, cls, D):
    """P: (G, 2) GT hình học, cls: (G,), D: (N, 2) detection -> y_label (N,), dist (N,), mask GT đã khớp (G,)."""
    y = np.full(len(D), -1); dist = np.full(len(D), np.nan); hit = np.zeros(len(P), bool)
    if len(P) and len(D):
        d = np.linalg.norm(P[:, None] - D[None], axis=2)
        gi, di = linear_sum_assignment(np.where(d <= MATCH_PX, d, 1e6))
        ok = d[gi, di] <= MATCH_PX
        y[di[ok]] = cls[gi[ok]]; dist[di[ok]] = d[gi[ok], di[ok]]; hit[gi[ok]] = True
    return y, dist, hit


# CHƯƠNG TRÌNH CHÍNH
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="cells.csv"); ap.add_argument("--out", default="nodes.csv")
    a = ap.parse_args()
    cells = pd.read_csv(WORK / a.cells)
    ann = load_annotations()
    fold_of = assign_folds(ann)
    split_of = dict(zip(ann.image_filename, ann.split))
    gt_by = dict(tuple(ann.groupby("image_filename")))
    parts, summ = [], []
    # KHỐI 1. Mỗi ảnh: điểm nào trùng nhãn thì nhận lớp đó, còn lại là -1;
    # nhãn bị bỏ sót được thêm vào để train.
    for f in sorted(set(cells.image_filename) | set(ann.image_filename)):
        g = cells[cells.image_filename == f]
        D = g[["x", "y"]].to_numpy()
        base = dict(image_filename=f, split=split_of.get(f, "test"), fold=fold_of.get(f, -2))
        if f in gt_by:
            gt = gt_by[f]; P = to_geom(gt[["x", "y"]].to_numpy()); cls = gt["class"].to_numpy()
            y, dist, hit = match_image(P, cls, D)
            summ.append(pd.DataFrame(dict(split=base["split"], cls=cls, hit=hit)))
            add = pd.DataFrame(dict(x=P[~hit, 0], y=P[~hit, 1], det_score=0.0, y_label=cls[~hit], source="gt_added", match_dist=np.nan))
        else:
            y, dist = np.full(len(D), -1), np.full(len(D), np.nan); add = None
        det = pd.DataFrame(dict(x=D[:, 0], y=D[:, 1], det_score=g.det_score.to_numpy(), y_label=y, source="det", match_dist=dist))
        part = pd.concat([det, add], ignore_index=True) if add is not None else det
        for k, v in base.items():
            part[k] = v
        parts.append(part)
    # KHỐI 2. Lưu bảng nút.
    nodes = pd.concat(parts, ignore_index=True)
    nodes.insert(0, "node_id", np.arange(len(nodes)))
    nodes = nodes[["node_id", "image_filename", "split", "fold", "x", "y", "det_score", "y_label", "source", "match_dist"]]
    nodes.to_csv(WORK / a.out, index=False, float_format="%.6f")

    # KHỐI 3. In tỉ lệ nhân tìm được theo từng lớp.
    s = pd.concat(summ)
    tab = s.groupby(["split", "cls"]).hit.agg(n_gt="size", recall="mean").reset_index()
    tab["label"] = tab.cls.map(dict(enumerate(CLASSES)))
    d = OUT / "t18_match"; d.mkdir(parents=True, exist_ok=True)
    tab.to_csv(d / "summary.csv", index=False)
    print(tab.pivot(index="label", columns="split", values="recall").round(3).to_string())
    det = nodes[nodes.source == "det"]
    print(f"\n{nodes.image_filename.nunique()} ảnh | node {len(nodes)} (detection {len(det)}, GT thêm {int((nodes.source == 'gt_added').sum())}) | "
          f"y = -1: {np.mean(det.y_label < 0):.1%} số detection")
    print("số ảnh mỗi fold:", nodes.groupby("fold").image_filename.nunique().to_dict(), "->", WORK / a.out)
