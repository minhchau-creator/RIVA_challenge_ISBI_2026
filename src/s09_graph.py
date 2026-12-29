"""BLOCK 9 — Đồ thị kNN cả ảnh. Node = tế bào, cạnh nối k hàng xóm gần nhất (k = 6–10),
đặc trưng cạnh = [khoảng cách / 100px, hướng dx, hướng dy] (vector đơn vị).

Chạy thử:  python src/s09_graph.py --nodes_csv nodes_limit.csv --k 8
Kết quả:   outputs/pipeline_ver1/s09_graph/graph_example.png  + thống kê bậc, khoảng cách cạnh
Hàm dùng ở block sau:  build_knn(xy, k) -> nbr (N, k) long, nmask (N, k) bool, efeat (N, k, 3) float
  nmask=False là ô đệm (khi ảnh có ít hơn k+1 node).
"""
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import WORK, OUT, ID2CLASS, load_image


def build_knn(xy, k=8, scale=100.0):
    xy = np.asarray(xy, np.float32).reshape(-1, 2)
    N = len(xy)
    k_eff = max(0, min(k, N - 1))
    nbr = np.tile(np.arange(N)[:, None], (1, k)); nmask = np.zeros((N, k), bool)
    if k_eff:
        D = np.linalg.norm(xy[:, None] - xy[None], axis=2); np.fill_diagonal(D, np.inf)
        nn_ = np.argsort(D, axis=1)[:, :k_eff]
        nbr[:, :k_eff] = nn_; nmask[:, :k_eff] = True
    d = xy[nbr] - xy[:, None]                                  # (N, k, 2)
    dist = np.linalg.norm(d, axis=2, keepdims=True)
    ef = np.concatenate([dist / scale, d / np.maximum(dist, 1e-6)], axis=2) * nmask[..., None]
    return torch.from_numpy(nbr).long(), torch.from_numpy(nmask), torch.from_numpy(ef.astype(np.float32))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes_csv", default="nodes_limit.csv")
    ap.add_argument("--image", default="")
    ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args()
    nodes = pd.read_csv(WORK / a.nodes_csv)
    f = a.image or nodes.image_filename.iloc[0]
    g = nodes[nodes.image_filename == f].reset_index(drop=True)
    nbr, nmask, ef = build_knn(g[["x", "y"]].to_numpy(), a.k)
    print(f"{f}: {len(g)} node | nbr {tuple(nbr.shape)} | efeat {tuple(ef.shape)}")
    dist = ef[..., 0][nmask].numpy() * 100
    print(f"Khoảng cách cạnh (px): trung vị {np.median(dist):.0f}, p90 {np.percentile(dist, 90):.0f}, max {dist.max():.0f}")

    plt.figure(figsize=(9, 9)); plt.imshow(load_image(f), alpha=.6)
    xy = g[["x", "y"]].to_numpy()
    for i in range(len(g)):
        for j in nbr[i][nmask[i]].tolist():
            plt.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], c="gray", lw=.4)
    for lab, grp in g.groupby("y_label"):
        plt.scatter(grp.x, grp.y, s=25 if lab >= 0 else 8, c=None if lab >= 0 else "k", label="-1" if lab < 0 else ID2CLASS[lab], zorder=3)
    plt.legend(fontsize=7); plt.axis("off"); plt.title(f"{f}: kNN k={a.k}")
    d_ = OUT / "s09_graph"; d_.mkdir(parents=True, exist_ok=True)
    plt.savefig(d_ / "graph_example.png", dpi=80, bbox_inches="tight"); plt.close(); print("Đã lưu", d_ / "graph_example.png")
