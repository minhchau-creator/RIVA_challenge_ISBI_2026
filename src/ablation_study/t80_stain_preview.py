"""Kiểm tra bằng mắt + bằng số phép đổi kiểu nhuộm theo slide (t62 --stain_p), chạy LOCAL.
Hàng = tế bào NILM của 1 slide hồng, 1 slide xanh; cột = ảnh gốc + đổi sang kiểu nhuộm của các slide đích (hồng nhất, xanh nhất, sáng nhất, tối nhất).
Số: Spearman giữa độ xanh trước / sau trong một slide (phép đổi có giữ thứ tự màu GIỮA các tế bào không).
Chạy:  python src/ablation_study/t80_stain_preview.py  ->  outputs/pipeline_3/t80_stain_preview.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t62_mslora as T                                                    # noqa: E402
from config import OUT, load_image, images_of                           # noqa: E402

T.raw_image = load_image                                                  # local: không ghi cache .npy


def blue(x):
    v = x.permute(0, 2, 3, 1); w = v.mean(-1) < 215 / 255
    return float((((v[..., 2] - v[..., 0]) / (v[..., 2] + v[..., 0] + 1e-6))[w]).mean())


def crop(name, gx, gy, half=112):
    im = load_image(name); y0, x0 = max(0, int(gy) - half), max(0, int(gx) - half)
    c = im[y0:y0 + 2 * half, x0:x0 + 2 * half]
    return torch.from_numpy(c.copy()).float().permute(2, 0, 1)[None] / 255


if __name__ == "__main__":
    S = T.slide_lab_stats(images_of("train"))
    print(S.describe().loc[["min", "50%", "max"]].round(1).to_string())
    # a* cao = hồng, b* thấp = xanh  (LAB)
    pink, bluest, light, dark = S.A.idxmax(), S.B.idxmin(), S.L.idxmax(), S.L.idxmin()
    t = pd.read_csv(OUT / "t79_proof" / "cells_blue.csv"); t = t[(t.split == "train") & (t.cls == "NILM") & t.blue.notna() & t.gx.between(120, 900) & t.gy.between(120, 900)]
    by = t.groupby("slide").blue.agg(["median", "size"]); by = by[by["size"] >= 30]
    srcs = [by["median"].idxmin(), by["median"].idxmax()]
    tg = [("hồng nhất", pink), ("xanh nhất", bluest), ("sáng nhất", light), ("tối nhất", dark)]
    fig, ax = plt.subplots(2, 5, figsize=(14, 6.2))
    for i, s_ in enumerate(srcs):
        r = t[t.slide == s_].iloc[len(t[t.slide == s_]) // 2]; x = crop(r.image_filename, r.gx, r.gy)
        ax[i, 0].imshow(x[0].permute(1, 2, 0)); ax[i, 0].set_title(f"GỐC: {s_}\n(xanh {blue(x):+.2f})", fontsize=10.5, fontweight="bold")
        for j, (nm, d) in enumerate(tg, 1):
            y = T.stain_transfer(x, S.loc[s_].to_numpy(np.float32), S.loc[d].to_numpy(np.float32))
            ax[i, j].imshow(y[0].permute(1, 2, 0)); ax[i, j].set_title(f"-> {nm}: {d}\n(xanh {blue(y):+.2f})", fontsize=10)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Đổi kiểu nhuộm theo slide (t62 --stain_p): cùng một tế bào NILM, hình thái giữ nguyên, kiểu nhuộm đổi theo slide đích", fontsize=12.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "t80_stain_preview.png", dpi=140)
    for s_ in srcs:
        g = t[t.slide == s_].head(60); b0, b1 = [], []
        tgt = S.loc[bluest if s_ == srcs[0] else pink].to_numpy(np.float32)
        for r in g.itertuples():
            x = crop(r.image_filename, r.gx, r.gy, 40); b0.append(blue(x)); b1.append(blue(T.stain_transfer(x, S.loc[s_].to_numpy(np.float32), tgt)))
        print(f"{s_}: độ xanh TB {np.mean(b0):+.3f} -> {np.mean(b1):+.3f}; Spearman thứ tự trong slide = {spearmanr(b0, b1)[0]:.3f} (n={len(g)})")
    print("->", OUT / "t80_stain_preview.png")
