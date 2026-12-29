"""PHÂN TÍCH · INFL và các lớp hay bị hút về INFL (LSIL, ASCUS, ASCH, HSIL, NILM): đặc trưng NHÂN nào tách được chúng? (CPU, ~10–20 phút)
Chỉ đặc trưng của NHÂN và vành sát quanh nhân (RIVA: phết thông thường, tế bào chồng nhau -> không tách bào tương). Mỗi tế bào GT (train + val):
  hình dạng: diện tích, trục dài / ngắn, độ tròn, độ đặc, độ gồ ghề viền (CV khoảng cách viền-tâm)
  nhiễm sắc (kênh hematoxylin H, tách màu HED): OD trung bình / p10 / p90 / độ lệch, độ hạt (H − làm mờ), entropy xám, GLCM tương phản / đồng nhất
  viền: độ sắc cạnh (gradient trên viền) · quầng sáng quanh nhân (koilocyte): xám / H vành 1–6 px TRỪ vành 10–20 px (bỏ pixel nhân khác)
  đa nhân: số nhân cùng cỡ (tỉ lệ diện tích .5–2) có tâm trong 1.5 × đường kính · tương đối theo ẢNH: log diện tích, H, xám TRỪ trung vị các nhân của ảnh
Kết quả: AUC từng đặc trưng cho từng cặp (INFL vs X) + AUC GỘP (logistic, CV 5 phần THEO SLIDE) + trung vị theo lớp.
Ra: <RIVA3_OUT>/an_infl/{cell_features.csv, auc_pairs.csv, medians.csv}
Chạy:  python -u src/ablation_study/an_infl_features.py [--limit 0]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import OUT, CLASSES, load_annotations, load_image, load_mask, to_geom, slide_of   # noqa: E402

PAIRS = ("LSIL", "ASCUS", "ASCH", "HSIL", "NILM")


def cell_feats(img_g, H, lab, L, cents, areas, med):
    from skimage.measure import regionprops, shannon_entropy
    from skimage.feature import graycomatrix, graycoprops
    sl = ndi.find_objects((lab == L).astype(np.int32))[0]; pad = 22
    y0, x0 = max(sl[0].start - pad, 0), max(sl[1].start - pad, 0); y1, x1 = min(sl[0].stop + pad, lab.shape[0]), min(sl[1].stop + pad, lab.shape[1])
    lb = lab[y0:y1, x0:x1]; m = lb == L; g = img_g[y0:y1, x0:x1]; h = H[y0:y1, x0:x1]
    rp = regionprops(m.astype(np.uint8))[0]; a = float(m.sum())
    by, bx = np.nonzero(m ^ ndi.binary_erosion(m)); cy, cx = rp.centroid; rr = np.hypot(by - cy, bx - cx)
    hv, gv = h[m], g[m]; fine = (h - ndi.gaussian_filter(h, 1.5))[m]
    edge = ndi.generic_gradient_magnitude(ndi.gaussian_filter(g, 1.0), ndi.sobel)[m ^ ndi.binary_erosion(m)]
    other = (lb > 0) & ~m
    r1 = ndi.binary_dilation(m, iterations=6) & ~m & ~other; r2 = ndi.binary_dilation(m, iterations=20) & ~ndi.binary_dilation(m, iterations=10) & ~other
    q = np.clip((g[sl[0].start - y0:sl[0].stop - y0, sl[1].start - x0:sl[1].stop - x0] * 31).astype(np.uint8), 0, 31)
    glcm = graycomatrix(q, [1], [0, np.pi / 2], levels=32, symmetric=True, normed=True)
    d_eq = 2 * np.sqrt(a / np.pi); dc = np.hypot(cents[:, 0] - (cx + x0), cents[:, 1] - (cy + y0))
    same = (dc > 1) & (dc < 1.5 * d_eq) & (areas > .5 * a) & (areas < 2 * a)
    return dict(area=a, log_area=np.log(a), major=rp.major_axis_length, minor=rp.minor_axis_length, ecc=rp.eccentricity, solidity=rp.solidity,
                circ=4 * np.pi * a / max(rp.perimeter, 1) ** 2, rough=float(rr.std() / max(rr.mean(), 1e-6)),
                h_mean=float(hv.mean()), h_p90=float(np.percentile(hv, 90)), h_p10=float(np.percentile(hv, 10)), h_std=float(hv.std()), h_fine=float(fine.std()),
                g_mean=float(gv.mean()), entropy=float(shannon_entropy((gv * 255).astype(np.uint8))),
                glcm_contrast=float(graycoprops(glcm, "contrast").mean()), glcm_homog=float(graycoprops(glcm, "homogeneity").mean()),
                edge=float(edge.mean()) if edge.size else np.nan,
                halo_g=float(g[r1].mean() - g[r2].mean()) if r1.any() and r2.any() else np.nan,
                halo_h=float(h[r1].mean() - h[r2].mean()) if r1.any() and r2.any() else np.nan,
                n_same=int(same.sum()), rel_log_area=np.log(a) - med["log_area"], rel_h=float(hv.mean()) - med["h"], rel_g=float(gv.mean()) - med["g"])


def main(a):
    from skimage.color import rgb2hed
    from sklearn.metrics import roc_auc_score
    ann = load_annotations(); ann = ann[ann.split.isin(["train", "val"])].reset_index(drop=True); xy = to_geom(ann[["x", "y"]].to_numpy())
    imgs = sorted(ann.image_filename.unique()); imgs = imgs[: a.limit] if a.limit else imgs; rows = []; t0 = time.time(); nomask = 0
    for k, f in enumerate(imgs):
        lab = load_mask(f)
        if lab is None:
            continue
        img = load_image(f); g = img.mean(-1) / 255.0; H = np.clip(rgb2hed(img)[..., 0], 0, None)
        ids = np.arange(1, lab.max() + 1); areas = ndi.sum(np.ones_like(lab), lab, ids); ok = areas >= 30
        cents = np.array(ndi.center_of_mass(np.ones_like(lab), lab, ids))[:, ::-1] if len(ids) else np.zeros((0, 2))
        hm, gm = ndi.mean(H, lab, ids), ndi.mean(g, lab, ids); keep = ok & (areas <= 5000)
        med = dict(log_area=float(np.median(np.log(areas[keep]))), h=float(np.median(hm[keep])), g=float(np.median(gm[keep]))) if keep.any() else None
        for i in np.flatnonzero(ann.image_filename.to_numpy() == f):
            x, y = xy[i]; L = int(lab[int(np.clip(y, 0, lab.shape[0] - 1)), int(np.clip(x, 0, lab.shape[1] - 1))])
            if L == 0 and len(cents):
                d = np.hypot(cents[:, 0] - x, cents[:, 1] - y); j = int(np.argmin(d)); L = int(ids[j]) if d[j] <= 10 else 0
            if L == 0 or med is None or areas[L - 1] < 30:
                nomask += 1; continue
            r = cell_feats(g, H, lab, L, cents, areas, med); r.update(image_filename=f, cls=CLASSES[int(ann["class"][i])], split=ann.split[i], gx=float(x), gy=float(y)); rows.append(r)
        if (k + 1) % 100 == 0 or k + 1 == len(imgs):
            print(f"[an] {k + 1}/{len(imgs)} ảnh | {len(rows)} tế bào có nhân | {(time.time() - t0) / 60:.1f} phút", flush=True)
    D = pd.DataFrame(rows); od = OUT / "an_infl"; od.mkdir(parents=True, exist_ok=True); D.to_csv(od / "cell_features.csv", index=False, float_format="%.5f")
    feats = [c for c in D.columns if c not in ("image_filename", "cls", "split", "area", "gx", "gy")]
    print(f"\n{len(D)} tế bào có nhân ({nomask} không ghép được nhân) | có nhân theo lớp: " + ", ".join(f"{c} {(D.cls == c).sum()}" for c in CLASSES), flush=True)
    med = D.groupby("cls")[feats].median().reindex(CLASSES); med.to_csv(od / "medians.csv", float_format="%.4f")
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    res, summ = {}, []
    for o in PAIRS:
        m = D.cls.isin(["INFL", o]).to_numpy(); y = (D.cls[m] == o).astype(int).to_numpy(); X = D.loc[m, feats]
        res[o] = {c: roc_auc_score(y, X[c].fillna(X[c].median())) for c in feats}
        grp = D.image_filename[m].map(slide_of).to_numpy(); pr = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, y, grp):
            pr[te] = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced")).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        summ.append(dict(cap=f"INFL vs {o}", n_INFL=int((y == 0).sum()), n_khac=int(y.sum()), AUC_gop_CV_slide=roc_auc_score(y, pr)))
    A = pd.DataFrame(res); A.to_csv(od / "auc_pairs.csv", float_format="%.3f")
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 60)
    print("\n== AUC GỘP mọi đặc trưng nhân (logistic, CV theo slide)\n" + pd.DataFrame(summ).round(3).to_string(index=False), flush=True)
    S = A.copy(); S["max_lech"] = (A - .5).abs().max(1); S = S.sort_values("max_lech", ascending=False).drop(columns="max_lech")
    print("\n== AUC từng đặc trưng (> .5: lớp kia CAO hơn INFL; < .5: THẤP hơn), sắp theo độ tách lớn nhất\n" + S.round(3).to_string(), flush=True)
    print("\n== TRUNG VỊ theo lớp (đặc trưng tách tốt nhất)\n" + med[list(S.index[:12])].round(3).to_string(), flush=True)
    print(f"\n-> {od}\n=== DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0, help="chỉ chạy N ảnh đầu (thử)")
    main(ap.parse_args())
