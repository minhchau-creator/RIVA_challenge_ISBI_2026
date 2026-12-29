"""BLOCK 3 — Khớp Hungarian giữa detection và điểm GT (< 15 px -> nhãn, không khớp -> y = -1,
GT bị sót vẫn được thêm vào) + chia 5 fold theo SLIDE (val chính thức = hold-out, fold = -1).

Chạy:  python src/s03_match_gt.py --source rtdetr      (dùng detections.csv của s02)
       python src/s03_match_gt.py --source cellpose    (dùng tâm nhân từ RIVA_mask, để thử khi chưa có detector)
Kết quả: preprocessed_data/pipeline_ver1/nodes.csv
         outputs/pipeline_ver1/s03_match_gt/{summary.csv, match_distance.png, example.png}
Cột nodes.csv: node_id, image_filename, split, fold, x, y, det_score, y_label, source ('det' | 'gt_added')
"""
import argparse
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import StratifiedGroupKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import WORK, OUT, MASK_DIR, MATCH_PX, N_FOLDS, SEED, CLASS2ID, ID2CLASS, load_annotations, load_image, image_path


def detections_from_cellpose(image_names):
    """Tâm từng nhân trong RIVA_mask làm 'detection' (det_score = 1). Dùng để thử pipeline khi chưa có RT-DETR."""
    rows = []
    for f in image_names:
        split_dir = image_path(f).parent.name                      # train / val / test
        split_dir = {"test": "test_prelim"}.get(split_dir, split_dir)
        mask = np.load(MASK_DIR / split_dir / (f[:-4] + ".npz"))["mask"]
        ids = np.unique(mask)
        ids = ids[ids > 0]
        for cy, cx in ndi.center_of_mass(mask > 0, mask, ids):
            rows.append((f, float(cx), float(cy), 1.0))
    return pd.DataFrame(rows, columns=["image_filename", "x", "y", "det_score"])


def slide_of(name):
    """Tên slide = tên ảnh bỏ số thứ tự cuối, ví dụ 'LSIL_45_3.png' -> 'LSIL_45'. Các ảnh cùng slide rất giống nhau (cùng nhuộm, cùng bệnh nhân)."""
    return name.rsplit("_", 1)[0]


def assign_folds(ann):
    """Fold theo SLIDE (không phải theo ảnh) cho tập train, stratify theo nhãn tế bào; ảnh val chính thức -> fold = -1 (hold-out).
    Chia theo slide để các ảnh cùng slide không rơi vào fold khác nhau (tránh rò rỉ giữa fold huấn luyện và fold giữ lại)."""
    tr = ann[ann.split == "train"].reset_index(drop=True)
    skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    groups = tr.image_filename.map(slide_of)
    fold_of = {}
    for f, (_, te) in enumerate(skf.split(tr, tr.class_name, groups=groups)):
        for name in tr.image_filename.iloc[te].unique():
            fold_of[name] = f
    for name in ann[ann.split == "val"].image_filename.unique():
        fold_of[name] = -1
    return fold_of


def match_image(gt, det):
    """gt: DataFrame x,y,class ; det: DataFrame x,y,det_score. Trả (nodes DataFrame, khoảng cách các cặp khớp)."""
    g = gt[["x", "y"]].to_numpy(); d = det[["x", "y"]].to_numpy()
    dist = np.linalg.norm(g[:, None] - d[None], axis=2) if len(g) and len(d) else np.zeros((len(g), len(d)))
    y_label = np.full(len(det), -1)
    matched_gt = np.zeros(len(gt), bool)
    dists = []
    if dist.size:
        cost = np.where(dist <= MATCH_PX, dist, 1e6)
        gi, di = linear_sum_assignment(cost)
        for i, j in zip(gi, di):
            if dist[i, j] <= MATCH_PX:
                y_label[j] = int(gt["class"].iloc[i]); matched_gt[i] = True; dists.append(dist[i, j])
    nodes = det.copy(); nodes["y_label"] = y_label; nodes["source"] = "det"
    missed = gt[~matched_gt]
    added = pd.DataFrame({"image_filename": missed.image_filename.values, "x": missed.x.values, "y": missed.y.values,
                          "det_score": 1.0, "y_label": missed["class"].values, "source": "gt_added"})
    return pd.concat([nodes, added], ignore_index=True), dists


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["rtdetr", "cellpose"], default="rtdetr")
    ap.add_argument("--det_csv", default=str(WORK / "detections.csv"))
    ap.add_argument("--limit_images", type=int, default=0)
    a = ap.parse_args()

    ann = load_annotations()
    names = sorted(ann.image_filename.unique())
    if a.limit_images:
        names = names[:a.limit_images]
    det_all = (detections_from_cellpose(names) if a.source == "cellpose" else pd.read_csv(a.det_csv))
    fold_of = assign_folds(ann)

    all_nodes, all_d = [], []
    for f in names:
        gt = ann[ann.image_filename == f]
        det = det_all[det_all.image_filename == f]
        n, dd = match_image(gt, det)
        n["split"] = gt.split.iloc[0]; n["fold"] = fold_of[f]
        all_nodes.append(n); all_d += dd
    nodes = pd.concat(all_nodes, ignore_index=True)
    nodes.insert(0, "node_id", np.arange(len(nodes)))
    nodes = nodes[["node_id", "image_filename", "split", "fold", "x", "y", "det_score", "y_label", "source"]]
    out_csv = WORK / ("nodes.csv" if not a.limit_images else "nodes_limit.csv")
    nodes.to_csv(out_csv, index=False)

    # ---- thống kê ----
    gt_ann = ann[ann.image_filename.isin(names)]
    rows = []
    for name, cid in CLASS2ID.items():
        n_gt = int((gt_ann["class"] == cid).sum())
        n_det = int(((nodes.y_label == cid) & (nodes.source == "det")).sum())
        n_add = int(((nodes.y_label == cid) & (nodes.source == "gt_added")).sum())
        rows.append(dict(label=name, n_gt=n_gt, matched=n_det, missed_added=n_add, recall=round(n_det / max(1, n_gt), 3)))
    summ = pd.DataFrame(rows)
    d_ = OUT / "s03_match_gt"; d_.mkdir(parents=True, exist_ok=True)
    summ.to_csv(d_ / "summary.csv", index=False)
    print(summ.to_string(index=False))
    n_det_nodes = int((nodes.source == "det").sum())
    print(f"\nẢnh: {len(names)} | node: {len(nodes)} (detection {n_det_nodes}, GT thêm vào {int((nodes.source == 'gt_added').sum())})")
    print(f"Node y=-1 (detection không khớp GT): {int(((nodes.y_label == -1)).sum())} = {100 * (nodes.y_label == -1).mean():.1f}% tổng node; trung bình {n_det_nodes / len(names):.0f} detection/ảnh")
    print("Số ảnh mỗi fold:", nodes.drop_duplicates('image_filename').fold.value_counts().sort_index().to_dict())

    plt.figure(figsize=(5, 3.5)); plt.hist(all_d, bins=30); plt.axvline(MATCH_PX, c="r"); plt.xlabel("khoảng cách detection–GT (px)")
    plt.tight_layout(); plt.savefig(d_ / "match_distance.png", dpi=90); plt.close()

    f0 = names[0]; g = nodes[nodes.image_filename == f0]
    plt.figure(figsize=(9, 9)); plt.imshow(load_image(f0))
    for lab, grp in g.groupby("y_label"):
        plt.scatter(grp.x, grp.y, s=30 if lab >= 0 else 10, label="không khớp (-1)" if lab < 0 else ID2CLASS[lab],
                    c="lightgray" if lab < 0 else None, edgecolors="k", linewidths=.4)
    plt.legend(fontsize=7); plt.title(f0); plt.axis("off"); plt.savefig(d_ / "example.png", dpi=80, bbox_inches="tight"); plt.close()
    print("Đã lưu", out_csv, "và hình trong", d_)
