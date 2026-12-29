"""ĐẶC TRƯNG VIỀN NHÂN + KIỂM TRA ĐỊNH NGHĨA ASCUS / LSIL (GT train + val, chạy LOCAL). Chỉ dùng nhân, KHÔNG dùng N/C hay bào tương.
Mỗi tế bào GT -> nhân CellposeSAM (như t81). Lấy 72 điểm trên đường viền, đo cường độ dọc pháp tuyến từ −5 đến +5 px:
  edge_contrast = sáng ngoài − sáng trong viền; edge_grad = độ dốc lớn nhất (độ sắc nét tuyệt đối); edge_steep = edge_grad / edge_contrast (sắc nét, khử tương phản);
  edge_cont = tỉ lệ điểm viền rõ (>= 50 % mức p75 của chính nhân) = độ LIỀN MẠCH; edge_gap = đoạn đứt dài nhất; edge_cv = độ không đều của viền.
Đường viền TINH (Otsu trong vùng nhân giãn 5 px, vì mask CellposeSAM làm mượt viền): area_r, solidity_r, circ_r, rough_r = chu vi / chu vi bao lồi, radial_cv.
Chất nhiễm sắc: h_cv, lap_var (Laplacian trong nhân), dark_frac. Tương đối: area_rel = diện tích / trung vị NILM cùng slide; *_rimg = giá trị / trung vị các nhân cùng ảnh.
Chạy:  python src/ablation_study/t85_nuc_edge.py [--workers 3]  ->  outputs/pipeline_3/t81_morph/{cells_edge.csv, pair_auc_edge.csv, fig_by_class_v2.png, gallery_ascus_lsil.png, ascus_lsil_area.csv}
"""
import argparse
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import ndimage
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import OUT, ANN_DIR, WORK, CLASSES, to_geom, slide_of, load_image, load_mask   # noqa: E402

D = OUT / "t81_morph"; NP = 72
PAIRS = [("NILM", "INFL"), ("ASCUS", "LSIL"), ("ASCUS", "NILM"), ("ASCUS", "INFL"), ("ASCH", "HSIL"), ("ASCH", "INFL"), ("ASCH", "LSIL"), ("ASCH", "SCC"), ("LSIL", "HSIL"), ("HSIL", "SCC")]
NEW = ["area_rel", "area_r", "edge_contrast", "edge_grad", "edge_steep", "edge_cont", "edge_gap", "edge_cv", "solidity_r", "circ_r", "rough_r", "radial_cv", "h_cv", "lap_var", "dark_frac", "edge_grad_rimg", "edge_contrast_rimg", "lap_var_rimg"]
RIMG = ["edge_grad", "edge_contrast", "lap_var"]


def longest_false(b):
    b = np.r_[b, b]; best = cur = 0
    for v in b:
        cur = 0 if v else cur + 1; best = max(best, cur)
    return min(best, NP) / NP


def nuc_feats(G, H, m, x0, y0, x1, y1, i):
    pad = 8; ys, xs = max(0, y0 - pad), max(0, x0 - pad); ye, xe = min(m.shape[0], y1 + pad + 1), min(m.shape[1], x1 + pad + 1)
    B = (m[ys:ye, xs:xe] == i).astype(np.uint8); g = G[ys:ye, xs:xe]; h = H[ys:ye, xs:xe]
    cs, _ = cv2.findContours(B, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=len).reshape(-1, 2).astype(np.float32)
    if len(c) < 12 or B.sum() < 30:
        return None
    k = np.linspace(0, len(c), NP, endpoint=False).astype(int); P = c[k]; P = np.stack([ndimage.gaussian_filter1d(P[:, j], 2, mode="wrap") for j in range(2)], 1)
    T = np.roll(P, -1, 0) - np.roll(P, 1, 0); N = np.stack([T[:, 1], -T[:, 0]], 1); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-6; cen = P.mean(0)
    N *= np.sign(((P - cen) * N).sum(1, keepdims=True) + 1e-6)
    s = np.arange(-5, 6); gs = cv2.GaussianBlur(g, (0, 0), 0.7)
    pr = ndimage.map_coordinates(gs, [(P[:, 1, None] + s * N[:, 1, None]).ravel(), (P[:, 0, None] + s * N[:, 0, None]).ravel()], order=1, mode="nearest").reshape(NP, len(s))
    con = pr[:, -3:].mean(1) - pr[:, :3].mean(1); gr = np.diff(pr, axis=1).max(1); p75 = np.percentile(con, 75); strong = con >= max(0.5 * p75, 5.0)
    out = dict(edge_contrast=float(con.mean()), edge_grad=float(gr.mean()), edge_steep=float(np.median(gr / np.maximum(con, 5.0))), edge_cont=float(strong.mean()), edge_gap=longest_false(strong), edge_cv=float(con.std() / (abs(con.mean()) + 1.0)))
    D5 = cv2.dilate(B, np.ones((11, 11), np.uint8)) > 0; thr, _ = cv2.threshold(g[D5].astype(np.uint8).reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    L, n = ndimage.label((g <= thr) & D5)
    if n:
        ov = ndimage.sum(B, L, range(1, n + 1)); R = ndimage.binary_fill_holes(L == int(np.argmax(ov)) + 1).astype(np.uint8)
    else:
        R = B
    cr, _ = cv2.findContours(R, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); q = max(cr, key=len); A = cv2.contourArea(q); per = cv2.arcLength(q, True); hull = cv2.convexHull(q)
    Q = q.reshape(-1, 2).astype(np.float32); r = np.linalg.norm(Q - Q.mean(0), axis=1)
    out.update(area_r=float(A), solidity_r=float(A / (cv2.contourArea(hull) + 1e-6)), circ_r=float(4 * np.pi * A / (per ** 2 + 1e-6)), rough_r=float(per / (cv2.arcLength(hull, True) + 1e-6)), radial_cv=float(r.std() / (r.mean() + 1e-6)))
    E = cv2.erode(B, np.ones((3, 3), np.uint8)) > 0
    if E.sum() < 15:
        E = B > 0
    hv, gv = h[E], g[E]; lap = cv2.Laplacian(gs.astype(np.float32), cv2.CV_32F)[E]
    out.update(h_cv=float(hv.std() / (hv.mean() + 1e-6)), lap_var=float(lap.var()), dark_frac=float((gv < gv.mean() - gv.std()).mean()))
    return out


def one_image(im, a, t):
    from skimage.color import rgb2hed
    m = load_mask(im)
    if m is None:
        return []
    img = load_image(im); G = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32); H = np.clip(rgb2hed(img)[..., 0], 0, None).astype(np.float32)
    C = t[["cx", "cy"]].to_numpy(); ids = t.nuc_id.to_numpy(); tree = cKDTree(C); pos = {v: j for j, v in enumerate(ids)}; S = m.shape[0]; want = {}
    for r in a.itertuples():
        ix, iy = int(np.clip(r.gx, 0, S - 1)), int(np.clip(r.gy, 0, S - 1)); i = m[iy, ix]
        if i == 0 or i not in pos:
            d, j = tree.query([r.gx, r.gy])
            if d > 10:
                continue
            i = ids[j]
        want.setdefault(int(i), []).append(r)
    rng = np.random.default_rng(zlib.crc32(im.encode())); other = rng.choice(ids, min(60, len(ids)), replace=False)
    objs = ndimage.find_objects(m); F = {}
    for i in set(want) | set(int(v) for v in other):
        if i - 1 >= len(objs) or objs[i - 1] is None:
            continue
        sl = objs[i - 1]; f = nuc_feats(G, H, m, sl[1].start, sl[0].start, sl[1].stop - 1, sl[0].stop - 1, i)
        if f:
            F[i] = f
    med = {k: float(np.median([v[k] for v in F.values()])) for k in RIMG} if F else {}
    rows = []
    for i, rs in want.items():
        if i not in F:
            continue
        for r in rs:
            n = t.iloc[pos[i]]; rows.append(dict(split=r.split, image=im, slide=slide_of(im), cls=r.class_name, gx=r.gx, gy=r.gy, nuc_id=i, area=float(n.area), dist_nuc=float(np.hypot(n.cx - r.gx, n.cy - r.gy)), **F[i], **{k + "_rimg": F[i][k] / (med[k] + 1e-6) for k in RIMG}))
    return rows


def cells(workers):
    f = D / "cells_edge.csv"
    if f.exists():
        return pd.read_csv(f)
    nuc = pd.read_csv(WORK / "nuclei.csv"); by = dict(iter(nuc.groupby("image_filename"))); As = []
    for sp in ("train", "val"):
        ann = pd.read_csv(ANN_DIR / f"{sp}.csv"); xy = to_geom(ann[["x", "y"]].to_numpy()); ann["gx"], ann["gy"] = xy[:, 0], xy[:, 1]; ann["split"] = sp; As.append(ann)
    ann = pd.concat(As); jobs = [(im, a) for im, a in ann.groupby("image_filename") if im in by]; print(len(jobs), "ảnh", flush=True); rows = []
    for k in range(0, len(jobs), 60):
        rows += sum(Parallel(n_jobs=workers)(delayed(one_image)(im, a, by[im]) for im, a in jobs[k:k + 60]), []); print(f"  {min(k + 60, len(jobs))}/{len(jobs)} ảnh, {len(rows)} tế bào", flush=True)
    t = pd.DataFrame(rows); ref = t[t.cls == "NILM"].groupby("slide").area.agg(["median", "size"]); ok = ref[ref["size"] >= 5]["median"]; t["area_rel"] = t.area / t.slide.map(ok)
    t.to_csv(f, index=False, float_format="%.5g"); return t


def auc_pair(d, a, b, c):
    g = d[d.cls.isin([a, b]) & d[c].notna()]; vals, w = [], []
    for _, s in g.groupby("slide"):
        na, nb = (s.cls == a).sum(), (s.cls == b).sum()
        if na >= 5 and nb >= 5:
            vals.append(roc_auc_score(s.cls == b, s[c])); w.append(na * nb)
    return (float(np.average(vals, weights=w)) if vals else np.nan), len(vals)


def gallery(t):
    rng = np.random.default_rng(0); fig, ax = plt.subplots(6, 10, figsize=(18, 11.4)); bins = [(0, 0.33, "nhỏ"), (0.33, 0.67, "vừa"), (0.67, 1.0, "to")]; row = 0
    for c in ("ASCUS", "LSIL"):
        s = t[t.cls == c]; q = s.area.rank(pct=True)
        for lo, hi, nm in bins:
            g = s[(q > lo) & (q <= hi)]; g = g.iloc[rng.permutation(len(g))[:10]]
            for j in range(10):
                A = ax[row, j]; A.axis("off")
                if j >= len(g):
                    continue
                r = g.iloc[j]; img = load_image(r.image); m = load_mask(r.image); x, y = int(r.gx), int(r.gy); R = 56; x0, y0 = max(0, x - R), max(0, y - R); cr = img[y0:y + R, x0:x + R].copy()
                cs, _ = cv2.findContours((m[y0:y + R, x0:x + R] == r.nuc_id).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(cr, cs, -1, (0, 255, 0), 1)
                A.imshow(cr); A.set_title(f"{r.slide} · {int(r.area)}", fontsize=7.5)
            ax[row, 0].text(-0.05, 0.5, f"{c}\n{nm}", transform=ax[row, 0].transAxes, ha="right", va="center", fontsize=11, fontweight="bold"); row += 1
    fig.suptitle("ASCUS và LSIL theo tam phân vị diện tích nhân (crop 112 px, viền xanh = mask CellposeSAM, số = diện tích px²)", x=0.01, ha="left", fontsize=13); fig.tight_layout(rect=(0.03, 0, 1, 0.97)); fig.savefig(D / "gallery_ascus_lsil.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=3); a = ap.parse_args(); t = cells(a.workers); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(len(t), "tế bào"); med = t.groupby("cls")[NEW + ["area"]].median().reindex(CLASSES); print("\nTRUNG VỊ theo lớp:"); print(med.round(3).T.to_string()); med.to_csv(D / "median_edge.csv", float_format="%.4g")
    rows = []
    for x, y in PAIRS:
        for sp in ("train", "val"):
            for c in NEW + ["area"]:
                w, n = auc_pair(t[t.split == sp], x, y, c); rows.append(dict(pair=f"{x}/{y}", split=sp, feat=c, within=w, n_slides=n))
    R = pd.DataFrame(rows); R.to_csv(D / "pair_auc_edge.csv", index=False, float_format="%.4f"); P = R.pivot_table(index="pair", columns=["feat", "split"], values="within").reindex([f"{x}/{y}" for x, y in PAIRS])
    print("\nAUC TRONG TỪNG SLIDE (train/val; giá trị lớp sau cao hơn):"); print(pd.DataFrame({c: P[c]["train"].map("{:.2f}".format) + "/" + P[c]["val"].map("{:.2f}".format) for c in ["area", "area_rel", "area_r", "edge_contrast", "edge_grad", "edge_steep", "edge_cont", "edge_gap"]}).to_string())
    print(pd.DataFrame({c: P[c]["train"].map("{:.2f}".format) + "/" + P[c]["val"].map("{:.2f}".format) for c in ["edge_cv", "solidity_r", "circ_r", "rough_r", "radial_cv", "h_cv", "lap_var", "dark_frac"]}).to_string())
    print("\nSố slide (train/val):"); print(R[R.feat == "area"].pivot(index="pair", columns="split", values="n_slides").reindex([f"{x}/{y}" for x, y in PAIRS]).to_string())
    # ASCUS vs LSIL: kiểm tra diện tích
    d = t[t.cls.isin(["ASCUS", "LSIL"])]
    print("\nASCUS vs LSIL: diện tích (trung vị)"); print(d.groupby(["split", "cls"]).agg(n=("area", "size"), slides=("slide", "nunique"), area=("area", "median"), area_r=("area_r", "median"), area_rel=("area_rel", "median"), dist_nuc=("dist_nuc", "median")).round(2).to_string())
    s = d.groupby(["slide", "cls"]).area.agg(["size", "median"]).unstack("cls"); s.columns = [f"{x}_{y}" for x, y in s.columns]; s["nilm_area"] = t[t.cls == "NILM"].groupby("slide").area.median(); s.to_csv(D / "ascus_lsil_area.csv", float_format="%.5g")
    both = s[(s.size_ASCUS >= 3) & (s.size_LSIL >= 3)]; print(f"\nSlide có cả ASCUS và LSIL (>= 3 mỗi lớp): {len(both)}; ASCUS to hơn LSIL ở {(both.median_ASCUS > both.median_LSIL).sum()} slide"); print(both.round(0).to_string())
    print("\nSlide có nhiều ASCUS nhất:"); print(s.sort_values("size_ASCUS", ascending=False).head(10).round(0).to_string())
    print("\nTỉ lệ so với NILM cùng slide (trung vị area_rel):"); print(t.groupby("cls").area_rel.describe()[["count", "25%", "50%", "75%"]].reindex(CLASSES).round(2).to_string())
    gallery(t)
    L = {"area_rel": "diện tích nhân / NILM cùng slide", "edge_steep": "độ sắc nét viền (khử tương phản)", "edge_grad_rimg": "độ dốc viền / trung vị ảnh", "edge_contrast_rimg": "tương phản viền / trung vị ảnh", "edge_cont": "độ liền mạch viền", "edge_gap": "đoạn viền đứt dài nhất", "edge_cv": "độ không đều của viền", "solidity_r": "độ lồi (viền tinh)", "rough_r": "độ gồ ghề (chu vi / chu vi bao lồi)", "radial_cv": "độ méo bán kính (viền tinh)", "h_cv": "độ không đều chất nhiễm sắc", "lap_var_rimg": "kết cấu Laplacian / trung vị ảnh"}
    fig, ax = plt.subplots(3, 4, figsize=(19, 12))
    for A, c in zip(ax.ravel(), L):
        A.boxplot([t[t.cls == k][c].dropna() for k in CLASSES], showfliers=False, widths=0.6, medianprops=dict(color="#0b0b0b", lw=2), patch_artist=True, boxprops=dict(facecolor="#a9c8ee", edgecolor="#2a78d6"))
        A.set_xticks(range(1, 9)); A.set_xticklabels(CLASSES, fontsize=9); A.set_title(L[c], loc="left", fontweight="bold"); A.grid(axis="y", color="#e4e3df"); A.set_axisbelow(True); A.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Đặc trưng viền nhân theo lớp (GT train + val, {len(t)} tế bào; hộp = phân vị 25–75)", fontsize=13, x=0.01, ha="left"); fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(D / "fig_by_class_v2.png", dpi=130); plt.close(fig)
    print("->", D, flush=True)
