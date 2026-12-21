"""Chẩn đoán LỆCH TÂM trên val: lệch 4.4 px của detector top1 là nhiễu click (không sửa được) hay lỗi detector (sửa được)?
(1) |d| của MỌI tập nút nodes*.csv trên val (RT-DETR sạch trên val, Kong đã thấy val, top1 sạch) -> nếu detector khác đặt tâm sát GT hơn nhiều thì là lỗi top1.
(2) top1: |d| theo khoảng cách mép, theo lớp GT, dx/dy có dấu ở 4 mép.
Chạy:  python -u src/stage3/an_center_err.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import WORK, ANN_DIR, CLASSES, to_label   # noqa: E402
from t134_objectness import match   # noqa: E402


# In thống kê độ lệch.
def summ(T):
    d = np.sqrt((T ** 2).sum(1))
    return f"n {len(d):5d} | |d| TB {d.mean():.2f} trung vị {np.median(d):.2f} | ≤2.5 px {np.mean(d <= 2.5):.1%} | ≤5 px {np.mean(d <= 5):.1%} | dx {np.median(T[:, 0]):+.2f} dy {np.median(T[:, 1]):+.2f}"


# Tính độ lệch tâm của các điểm khớp được với nhãn.
def errs(df, gt):
    y, g = match(df, gt); h = y == 1
    return df[h].reset_index(drop=True), g[h] - to_label(df[h][["x", "y"]].to_numpy(float))


# Chẩn đoán: tâm dự đoán lệch là do nhãn click không đều hay do detector.
def main():
    gt = pd.read_csv(ANN_DIR / "val.csv"); val = set(gt.image_filename); top = None
    print("(1) mọi tập nút trên val (nút trúng GT ≤ 15 px, Hungarian):", flush=True)
    for f in sorted(WORK.glob("nodes*.csv")):
        try:
            n = pd.read_csv(f, usecols=lambda c: c in {"image_filename", "x", "y", "source", "det_score", "split"})
        except Exception as e:                                                  # noqa: BLE001
            print(f"  {f.name}: bỏ qua ({e})"); continue
        if not {"image_filename", "x", "y"} <= set(n):
            continue
        n = n[n.image_filename.isin(val)]
        if "source" in n:
            n = n[n.source != "gt_added"]
        if not len(n):
            continue
        d, T = errs(n.reset_index(drop=True), gt); print(f"  {f.name:28s} {summ(T)}", flush=True)
        if f.name == "nodes_top1.csv":
            top = (d, T)
    if top is None:
        return
    d, T = top; xy = d[["x", "y"]].to_numpy(float); b = np.minimum(xy, 1024 - xy).min(1)
    print("\n(2) top1 theo khoảng cách tới mép ảnh:", flush=True)
    for lo, hi in ((0, 10), (10, 50), (50, 100), (100, 2000)):
        m = (b >= lo) & (b < hi); print(f"  mép {lo:4d}–{hi:<4d} px: {summ(T[m])}", flush=True)
    for nm, m in (("mép TRÁI x<50", xy[:, 0] < 50), ("mép PHẢI x>974", xy[:, 0] > 974), ("mép TRÊN y<50", xy[:, 1] < 50), ("mép DƯỚI y>974", xy[:, 1] > 974)):
        print(f"  {nm:16s}: {summ(T[m])}", flush=True)
    G = gt[["image_filename", "x", "y", "class"]]; lab = to_label(xy) + T            # toạ độ GT khớp
    k = pd.DataFrame(dict(image_filename=d.image_filename, gx=np.round(lab[:, 0], 2), gy=np.round(lab[:, 1], 2)))
    G = G.assign(gx=G.x.round(2), gy=G.y.round(2)).drop_duplicates(["image_filename", "gx", "gy"])
    c = k.merge(G[["image_filename", "gx", "gy", "class"]], on=["image_filename", "gx", "gy"], how="left")["class"].to_numpy()
    print("\n(3) top1 theo lớp GT:", flush=True)
    for i, cn in enumerate(CLASSES):
        m = c == i
        if m.sum():
            print(f"  {cn:6s}: {summ(T[m])}", flush=True)
    if "det_score" in d:
        s = d.det_score.to_numpy(); q = np.quantile(s, [.25, .5, .75])
        print("\n(4) top1 theo det (tứ phân vị):", flush=True)
        for j, m in enumerate((s < q[0], (s >= q[0]) & (s < q[1]), (s >= q[1]) & (s < q[2]), s >= q[2])):
            print(f"  Q{j + 1}: {summ(T[m])}", flush=True)


if __name__ == "__main__":
    main()
