"""KIỂM TRA: mask nhân CellposeSAM có GỘP cả cụm ENDO thành một khối không? (nghi vì 'nhân' ENDO đo ra gấp 2,64 lần trung vị ảnh, dù nhân nội mạc vốn nhỏ)
1. Định lượng, mọi lớp, mọi ảnh có mask: mỗi điểm GT -> instance mask tại điểm (hoặc instance gần nhất <= 10 px). Đo diện tích, solidity, diện tích / trung vị ảnh,
   và SỐ ĐIỂM GT KHÁC rơi vào cùng instance (>= 1 -> chắc chắn một mask chứa nhiều tế bào có nhãn).
2. Hình: --n ảnh có nhiều ENDO nhất: ảnh đủ + viền mọi mask + điểm GT; và ảnh phóng to quanh từng ENDO (mask khớp được tô màu).
Chạy:  python src/stage2/t93_endo_mask.py [--n 10]
Kết quả: <RIVA3_OUT>/t93_endo_mask/{stats_by_class.csv, points.csv, overview_<ảnh>.png, zoom_<ảnh>.png}
"""
# THƯ VIỆN (kiểm tra mask có gộp cả cụm ENDO không)
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import OUT, CLASSES, load_annotations, load_image, load_mask, to_geom   # noqa: E402

RES = OUT / "t93_endo_mask"
COL = {"NILM": "#2e9e62", "ENDO": "#ff00ff", "INFL": "#7b8794", "ASCUS": "#e6c229", "LSIL": "#2a78d6", "HSIL": "#d95f02", "ASCH": "#c0392b", "SCC": "#000000"}


# Tìm nhân tại một điểm.
def instance_at(m, x, y, r=10):
    xi, yi = int(np.clip(round(x), 0, m.shape[1] - 1)), int(np.clip(round(y), 0, m.shape[0] - 1))
    if m[yi, xi] > 0:
        return int(m[yi, xi])
    y0, y1, x0, x1 = max(yi - r, 0), min(yi + r + 1, m.shape[0]), max(xi - r, 0), min(xi + r + 1, m.shape[1]); w = m[y0:y1, x0:x1]
    yy, xx = np.nonzero(w)
    if len(yy) == 0:
        return 0
    d = (yy + y0 - yi) ** 2 + (xx + x0 - xi) ** 2; k = int(np.argmin(d))
    return int(w[yy[k], xx[k]]) if d[k] <= r * r else 0


# Độ đặc của hình nhân.
def solidity(m, i):
    c, _ = cv2.findContours((m == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not c:
        return np.nan
    c = max(c, key=cv2.contourArea); a = cv2.contourArea(c); h = cv2.contourArea(cv2.convexHull(c))
    return a / h if h > 0 else np.nan


# Đường viền mask.
def boundary(m):
    b = np.zeros(m.shape, bool); b[1:] |= m[1:] != m[:-1]; b[:, 1:] |= m[:, 1:] != m[:, :-1]
    return b & ((m > 0) | np.roll(m > 0, 1, 0) | np.roll(m > 0, 1, 1))


# Đo kích thước, độ đặc theo lớp.
def measure(ann):
    rows = []
    for f, g in ann.groupby("image_filename"):
        m = load_mask(f)
        if m is None:
            continue
        ids, areas = np.unique(m[m > 0], return_counts=True); amap = dict(zip(ids.tolist(), areas.tolist())); med = float(np.median(areas)) if len(areas) else np.nan
        xy = to_geom(g[["x", "y"]].to_numpy()); inst = np.array([instance_at(m, x, y) for x, y in xy]); share = pd.Series(inst[inst > 0]).value_counts()
        for (x, y), i, c in zip(xy, inst, g.class_name):
            rows.append(dict(image=f, cls=c, x=x, y=y, inst=i, has_mask=i > 0, area=amap.get(i, np.nan), area_rel=amap.get(i, np.nan) / med if i else np.nan,
                             n_gt_same_mask=int(share.get(i, 1)) - 1 if i else 0, n_nuc_img=len(areas), solidity=solidity(m, i) if i else np.nan))
    return pd.DataFrame(rows)


# Vẽ toàn ảnh.
def overview(f, P, out):
    img = load_image(f).copy(); m = load_mask(f); img[boundary(m)] = (0, 255, 255)
    fig, ax = plt.subplots(figsize=(10, 10)); ax.imshow(img); g = P[P.image == f]
    for c, h in g.groupby("cls"):
        ax.scatter(h.x, h.y, s=70 if c == "ENDO" else 30, facecolors="none", edgecolors=COL[c], linewidths=2 if c == "ENDO" else 1.2, label=f"{c} ({len(h)})")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.85); ax.axis("off")
    ax.set_title(f"{f}: {g.n_nuc_img.iloc[0]} mask nhân (viền vàng xanh) · vòng tròn = điểm GT", fontsize=11); fig.savefig(out / f"overview_{Path(f).stem}.png", dpi=110, bbox_inches="tight"); plt.close(fig)


# Vẽ phóng to.
def zoom(f, P, out, half=70, k=8):
    img = load_image(f); m = load_mask(f); g = P[(P.image == f) & (P.cls == "ENDO")].head(k)
    fig, axs = plt.subplots(2, len(g), figsize=(2.6 * len(g), 5.6), squeeze=False)
    for j, (_, r) in enumerate(g.iterrows()):
        x0, y0 = int(max(r.x - half, 0)), int(max(r.y - half, 0)); x1, y1 = x0 + 2 * half, y0 + 2 * half
        crop = img[y0:y1, x0:x1].copy(); mc = m[y0:y1, x0:x1]; axs[0, j].imshow(crop); axs[0, j].plot(r.x - x0, r.y - y0, "+", color="#ff00ff", ms=12, mew=2)
        ov = crop.copy(); ov[boundary(mc)] = (0, 255, 255)
        if r.inst:
            sel = mc == r.inst; ov[sel] = (0.5 * ov[sel] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
        axs[1, j].imshow(ov); axs[1, j].plot(r.x - x0, r.y - y0, "+", color="#ff00ff", ms=12, mew=2)
        t = f"{r.area:.0f} px² · {r.area_rel:.1f}×\nsolidity {r.solidity:.2f} · +{r.n_gt_same_mask} GT" if r.inst else "không có mask"
        axs[1, j].set_title(t, fontsize=8.5)
        for a in axs[:, j]:
            a.axis("off")
    axs[0, 0].set_title("ảnh gốc", fontsize=9, loc="left")
    fig.suptitle(f"{f}: ENDO phóng to (140 px). Hàng dưới: viền mask + mask khớp với điểm tô hồng", fontsize=11); fig.savefig(out / f"zoom_{Path(f).stem}.png", dpi=120, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=10); a = ap.parse_args(); RES.mkdir(parents=True, exist_ok=True)
    ann = load_annotations(); ann = ann[ann.class_name.isin(CLASSES)]
    P = measure(ann); P.to_csv(RES / "points.csv", index=False, float_format="%.3f"); print(f"{len(P)} điểm GT trên {P.image.nunique()} ảnh có mask", flush=True)
    S = P.groupby("cls").agg(n=("cls", "size"), co_mask=("has_mask", "mean"), dien_tich_px2=("area", "median"), gap_lan_trung_vi=("area_rel", "median"), solidity=("solidity", "median"),
                             mask_chua_them_GT=("n_gt_same_mask", lambda s: (s > 0).mean()), mask_chua_3_GT=("n_gt_same_mask", lambda s: (s >= 2).mean())).reindex(CLASSES)
    S.to_csv(RES / "stats_by_class.csv", float_format="%.3f"); pd.set_option("display.width", 200)
    print("\nTheo lớp (trung vị; 'mask_chua_them_GT' = tỉ lệ điểm mà mask của nó chứa thêm >= 1 điểm GT khác):\n" + S.round(3).to_string())
    top = P[P.cls == "ENDO"].image.value_counts().head(a.n)
    print("\n" + str(len(top)) + " ảnh nhiều ENDO nhất:\n" + top.to_string(), flush=True)
    for f in top.index:
        overview(f, P, RES); zoom(f, P, RES); print("  vẽ", f, flush=True)
    print("->", RES)
