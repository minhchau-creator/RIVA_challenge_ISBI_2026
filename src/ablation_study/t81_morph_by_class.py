"""SO SÁNH HÌNH THÁI / MÀU theo lớp cho các cặp hay nhầm (GT train + val, chạy LOCAL, đọc từng ảnh).
Mỗi tế bào GT -> nhân CellposeSAM chứa tâm hoặc gần nhất <= 10 px. Đặc trưng:
  area, circularity, solidity (độ lồi), eccentricity, perimeter (nuclei.csv); h_mean = độ đậm hematoxylin TB trong nhân; h_rel = h_mean / trung vị các nhân cùng ảnh;
  blue = độ xanh bào tương (B-R)/(B+R) ô 80 px, bỏ nhân và nền trắng; n50, n100 = số nhân khác trong 50 / 100 px (mật độ, tính cụm).
AUC cặp (a, b): P(giá trị của b > giá trị của a). 'pooled' = gộp mọi slide; 'within' = trung bình có trọng số AUC TRONG TỪNG SLIDE (slide có >= 5 tế bào mỗi lớp) -> khử chênh lệch giữa các slide.
Chạy:  python src/ablation_study/t81_morph_by_class.py  ->  outputs/pipeline_3/t81_morph/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import OUT, ANN_DIR, WORK, CLASSES, to_geom, slide_of, load_image, load_mask   # noqa: E402

D = OUT / "t81_morph"; D.mkdir(parents=True, exist_ok=True)
FEATS = ["area", "solidity", "circularity", "eccentricity", "perimeter", "h_mean", "h_rel", "blue", "n50", "n100"]
PAIRS = [("NILM", "INFL"), ("ENDO", "SCC"), ("ENDO", "HSIL"), ("HSIL", "SCC"), ("ASCH", "HSIL"), ("ASCH", "SCC"), ("LSIL", "HSIL"), ("INFL", "LSIL"), ("ASCUS", "LSIL"), ("ASCUS", "NILM")]


def cells():
    f = D / "cells.csv"
    if f.exists():
        return pd.read_csv(f)
    from skimage.color import rgb2hed
    nuc = pd.read_csv(WORK / "nuclei.csv"); by = {k: g for k, g in nuc.groupby("image_filename")}
    rows, miss = [], 0
    for sp in ("train", "val"):
        ann = pd.read_csv(ANN_DIR / f"{sp}.csv"); xy = to_geom(ann[["x", "y"]].to_numpy()); ann["gx"], ann["gy"] = xy[:, 0], xy[:, 1]
        for k, (im, a) in enumerate(ann.groupby("image_filename")):
            m = load_mask(im)
            if m is None or im not in by:
                miss += len(a); continue
            t = by[im].set_index("nuc_id"); C = t[["cx", "cy"]].to_numpy(); tree = cKDTree(C); ids = t.index.to_numpy()
            img = load_image(im); H = np.clip(rgb2hed(img)[..., 0], 0, None).astype(np.float32)
            hm = dict(zip(ids, ndimage.mean(H, m, ids))); med = float(np.median(list(hm.values())))
            nm = m > 0; white = img.mean(2) >= 215; S = m.shape[0]
            for r in a.itertuples():
                ix, iy = int(np.clip(r.gx, 0, S - 1)), int(np.clip(r.gy, 0, S - 1)); i = m[iy, ix]
                if i == 0 or i not in t.index:
                    d, j = tree.query([r.gx, r.gy])
                    if d > 10:
                        miss += 1; continue
                    i = ids[j]
                n = t.loc[i]; c = (n.cx, n.cy)
                y0, y1, x0, x1 = max(0, iy - 40), iy + 40, max(0, ix - 40), ix + 40
                keep = ~(nm[y0:y1, x0:x1] | white[y0:y1, x0:x1]); p = img[y0:y1, x0:x1][keep].astype(np.float32)
                rows.append(dict(split=sp, image=im, slide=slide_of(im), cls=r.class_name, area=n.area, solidity=n.solidity, circularity=n.circularity, eccentricity=n.eccentricity,
                                 perimeter=n.perimeter, h_mean=hm[i], h_rel=hm[i] / med, blue=float(((p[:, 2] - p[:, 0]) / (p[:, 2] + p[:, 0] + 1e-6)).mean()) if len(p) > 50 else np.nan,
                                 n50=len(tree.query_ball_point(c, 50)) - 1, n100=len(tree.query_ball_point(c, 100)) - 1))
            if k % 100 == 0:
                print(f"  {sp}: {k} ảnh", flush=True)
    t = pd.DataFrame(rows); t.to_csv(f, index=False, float_format="%.5g"); print("không ghép được nhân:", miss, "/ ghép", len(t), flush=True)
    return t


def auc_pair(d, a, b, f):
    g = d[d.cls.isin([a, b]) & d[f].notna()]; y = (g.cls == b).to_numpy()
    pooled = roc_auc_score(y, g[f]) if 0 < y.mean() < 1 and len(g) >= 20 else np.nan
    vals, w = [], []
    for _, s in g.groupby("slide"):
        na, nb = (s.cls == a).sum(), (s.cls == b).sum()
        if na >= 5 and nb >= 5:
            vals.append(roc_auc_score(s.cls == b, s[f])); w.append(na * nb)
    return pooled, (float(np.average(vals, weights=w)) if vals else np.nan), len(vals)


if __name__ == "__main__":
    t = cells(); pd.set_option("display.width", 250)
    print(f"{len(t)} tế bào có nhân"); print(t.groupby("cls").size().reindex(CLASSES).to_string())
    med = t.groupby("cls")[FEATS].median().reindex(CLASSES); med.to_csv(D / "median_by_class.csv", float_format="%.4g")
    print("\nTRUNG VỊ theo lớp (train + val):"); print(med.round(3).to_string())
    rows = []
    for a, b in PAIRS:
        for sp in ("train", "val"):
            for f in FEATS:
                p, w, n = auc_pair(t[t.split == sp], a, b, f)
                rows.append(dict(pair=f"{a}/{b}", split=sp, feat=f, pooled=p, within=w, n_slides=n))
    R = pd.DataFrame(rows); R.to_csv(D / "pair_auc.csv", index=False, float_format="%.4f")
    for col in ("pooled", "within"):
        print(f"\nAUC {col} (giá trị lớp sau cao hơn lớp trước; 0.5 = không khác). Mỗi ô: train / val")
        P = R.pivot_table(index="pair", columns=["feat", "split"], values=col).reindex([f"{a}/{b}" for a, b in PAIRS])
        print(pd.DataFrame({f: P[f]["train"].map("{:.2f}".format) + "/" + P[f]["val"].map("{:.2f}".format) for f in FEATS}).to_string())
    print("\nSố slide dùng cho 'within' (train/val):"); print(R[R.feat == "area"].pivot(index="pair", columns="split", values="n_slides").reindex([f"{a}/{b}" for a, b in PAIRS]).to_string())
    # lớp hiếm so với phần còn lại: độ lồi, độ tròn
    print("\nLớp vs TẤT CẢ lớp còn lại (AUC pooled train / val):")
    for c in ("ASCUS", "ASCH"):
        for f in ("solidity", "circularity", "area", "h_rel"):
            o = []
            for sp in ("train", "val"):
                d = t[(t.split == sp) & t[f].notna()]; o.append(roc_auc_score(d.cls == c, d[f]))
            print(f"  {c:6s} {f:12s} {o[0]:.3f} / {o[1]:.3f}")
    L = {"area": "diện tích nhân (px²)", "solidity": "độ lồi (solidity)", "circularity": "độ tròn", "h_rel": "độ đậm nhân / trung vị ảnh", "blue": "độ xanh bào tương", "n100": "số nhân khác trong 100 px"}
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    for a, f in zip(ax.ravel(), L):
        data = [t[(t.cls == c)][f].dropna() for c in CLASSES]
        a.boxplot(data, showfliers=False, widths=0.6, medianprops=dict(color="#0b0b0b", lw=2), patch_artist=True, boxprops=dict(facecolor="#a9c8ee", edgecolor="#2a78d6"))
        a.set_xticks(range(1, 9)); a.set_xticklabels(CLASSES, fontsize=9.5); a.set_title(L[f], loc="left", fontweight="bold"); a.grid(axis="y", color="#e4e3df"); a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Hình thái và màu theo lớp (GT train + val, {len(t)} tế bào ghép được nhân CellposeSAM; hộp = phân vị 25–75)", fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(D / "fig_by_class.png", dpi=140); plt.close(fig)
    show = ["area", "solidity", "circularity", "h_rel", "blue", "n100"]
    W = {sp: R[(R.split == sp)].pivot(index="pair", columns="feat", values="within").reindex([f"{a}/{b}" for a, b in PAIRS])[show] for sp in ("train", "val")}
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.6))
    for a, sp in zip(ax, ("train", "val")):
        im = a.imshow(W[sp].to_numpy(float), cmap="RdBu_r", vmin=0.2, vmax=0.8, aspect="auto")
        for i in range(W[sp].shape[0]):
            for j in range(W[sp].shape[1]):
                v = W[sp].iloc[i, j]; a.text(j, i, "·" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=10, color="white" if not np.isnan(v) and abs(v - 0.5) > 0.2 else "#0b0b0b")
        a.set_xticks(range(len(show))); a.set_xticklabels(show, rotation=25, ha="right"); a.set_yticks(range(len(W[sp]))); a.set_yticklabels(W[sp].index); a.set_title(f"{sp.upper()}: AUC trong từng slide (đỏ = lớp sau cao hơn)", loc="left", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.02); fig.savefig(D / "fig_pair_auc_within_slide.png", dpi=140, bbox_inches="tight"); plt.close(fig)
    print("->", D)
