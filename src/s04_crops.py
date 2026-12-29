"""BLOCK 4 — Crop hẹp 100x100 (nhân) và crop rộng 300x300 (ngữ cảnh), pad hằng (trắng) + mask token hợp lệ.

Chạy thử:  python src/s04_crops.py --nodes_csv nodes_limit.csv
Kết quả:   outputs/pipeline_ver1/s04_crops/crops_example.png  (crop hẹp, crop rộng, mask token ở các tế bào sát rìa)
Hàm dùng ở các block sau:  make_crops(img, centers)
"""
import argparse
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import WORK, OUT, CROP_SMALL, CROP_LARGE, VIT_IN, GRID, ID2CLASS, load_image
from s01_preprocess import stainnet_normalize


def crop_pad(img, cx, cy, size, fill=255):
    """Cắt size x size quanh (cx, cy). Phần ngoài ảnh được pad bằng hằng `fill`. Trả (crop, valid) với valid=True là pixel thật."""
    H, W = img.shape[:2]
    x0 = int(round(cx - size / 2)); y0 = int(round(cy - size / 2))
    crop = np.full((size, size, 3), fill, np.uint8)
    valid = np.zeros((size, size), bool)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + size), min(H, y0 + size)
    if sx1 > sx0 and sy1 > sy0:
        crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
        valid[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = True
    return crop, valid


def token_valid(valid_pix):
    """Mask pixel (size x size) -> mask token GRID x GRID (True = token chủ yếu là ảnh thật), duỗi thành (GRID*GRID,)."""
    m = cv2.resize(valid_pix.astype(np.float32), (GRID, GRID), interpolation=cv2.INTER_AREA)
    return (m > 0.5).reshape(-1)


def make_crops(img, centers):
    """img: uint8 (H, W, 3) (đã StainNet). centers: (N, 2) = (x, y).
    Trả:
      narrow (N, 100, 100, 3) uint8 và wide (N, 300, 300, 3) uint8 (CHƯA resize, để còn áp dụng biến thể flip/xoay),
      narrow_valid (N, 100, 100) bool, wide_valid (N, 300, 300) bool."""
    n, wd, nv, wv = [], [], [], []
    for cx, cy in centers:
        c, v = crop_pad(img, cx, cy, CROP_SMALL); n.append(c); nv.append(v)
        c, v = crop_pad(img, cx, cy, CROP_LARGE); wd.append(c); wv.append(v)
    return np.stack(n), np.stack(wd), np.stack(nv), np.stack(wv)


def to_vit_input(crop):
    """Crop uint8 (h, w, 3) -> uint8 (224, 224, 3) (phóng to hoặc thu nhỏ về kích thước ViT)."""
    interp = cv2.INTER_CUBIC if crop.shape[0] < VIT_IN else cv2.INTER_AREA
    return cv2.resize(crop, (VIT_IN, VIT_IN), interpolation=interp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes_csv", default="nodes_limit.csv")
    ap.add_argument("--image", default="")
    a = ap.parse_args()
    nodes = pd.read_csv(WORK / a.nodes_csv)
    f = a.image or nodes.image_filename.iloc[0]
    g = nodes[(nodes.image_filename == f) & (nodes.y_label >= 0)]
    edge = g[(g.x < 150) | (g.x > 874) | (g.y < 150) | (g.y > 874)]
    pick = pd.concat([edge.head(3), g.drop(edge.index).head(3)])
    img = stainnet_normalize(load_image(f))
    nar, wide, nv, wv = make_crops(img, pick[["x", "y"]].to_numpy())

    fig, ax = plt.subplots(4, len(pick), figsize=(2.6 * len(pick), 10.5))
    for i, r in enumerate(pick.itertuples()):
        ax[0, i].imshow(to_vit_input(nar[i])); ax[0, i].set_title(f"{ID2CLASS[r.y_label]}  hẹp", fontsize=9)
        ax[1, i].imshow(to_vit_input(wide[i])); ax[1, i].set_title("rộng (300→224)", fontsize=9)
        ax[2, i].imshow(wv[i], cmap="gray", vmin=0, vmax=1); ax[2, i].set_title("mask pixel hợp lệ", fontsize=9)
        ax[3, i].imshow(token_valid(wv[i]).reshape(GRID, GRID), cmap="gray", vmin=0, vmax=1)
        ax[3, i].set_title(f"mask token {GRID}x{GRID}", fontsize=9)
    for x_ in ax.ravel(): x_.axis("off")
    d = OUT / "s04_crops"; d.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(); plt.savefig(d / "crops_example.png", dpi=80); plt.close()
    print("narrow", nar.shape, "wide", wide.shape, "| token hợp lệ crop rộng:", [int(token_valid(m).sum()) for m in wv], f"/ {GRID * GRID}")
    print("Đã lưu", d / "crops_example.png")
