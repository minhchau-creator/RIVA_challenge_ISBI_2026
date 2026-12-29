"""THỬ · hậu xử lý kiểu bạn của user (MeanHead dời tâm + Objectness chấm lại điểm) trên detector TỰ TRAIN RT-DETR (val SẠCH). CPU ~15-25 phút.
Khác bản gốc (Center-DETR): không có đặc trưng neck của detector -> dùng Tier66 (66 đặc trưng màu / kết cấu, chép từ code của bạn)
+ đặc trưng HƯỚNG (tâm khối hematoxylin r 8/12/20, gradient TB, tâm nhân CellposeSAM gần nhất) + det / p_tb / xác suất lớp của v6.
Học trên VAL, CV 5 phần THEO SLIDE (RT-DETR chưa thấy val -> không 'thuộc bài' như head #18 học trên train); test = model học trên cả val.
  MeanHead (HGB hồi quy dx, dy, dời <= 20 px) — đích 'cons' = TRUNG BÌNH các bác sĩ (file cụm nhiều bác sĩ của RIVA trên GitHub), 'gt' = điểm GT (đối chứng)
  Objectness (HGB phân loại 'khớp GT <= 15 px') -> điểm q thay det_score
Ghi pred (của pred v6 pipeline tự làm MS_bg_t90_flat_allR_cw0): _pq (điểm q), _pmc (dời về trung bình bác sĩ), _pmg (dời về GT), _pqmc (cả hai).
Chạy:  bash -c "source configs/riva_env.sh && python -u src/ablation_study/exp_rtdetr_post.py"   (cần nuclei.csv của stage 0)
"""
import base64
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import WORK, OUT, CLASSES, load_annotations, load_image, to_geom, slide_of   # noqa: E402
from tier66 import scalar_features   # noqa: E402

BASE = "MS_bg_t90_flat_allR_cw0"
BLOB = "9cd5ba449907d357432ed87893275cf6c9c310b4"                          # all_annotations_clustered.csv của LIA-DiTella/RIVA (như code của bạn)


def reader_clusters(cache):
    p = cache / "all_annotations_clustered.csv"
    if not p.exists():
        req = Request("https://api.github.com/repos/LIA-DiTella/RIVA/git/blobs/" + BLOB, headers={"Accept": "application/vnd.github+json", "User-Agent": "riva-thesis"})
        with urlopen(req, timeout=120) as r:
            data = base64.b64decode(json.load(r)["content"])
        if hashlib.sha1(f"blob {len(data)}\x00".encode() + data).hexdigest() != BLOB:
            raise ValueError("file cụm nhiều bác sĩ sai checksum")
        p.write_bytes(data)
    return pd.read_csv(p)


def consensus(gt, clus):
    """Mỗi GT (toạ độ nhãn) -> trung bình các điểm bác sĩ cùng cụm (cụm chứa điểm trùng GT <= 0.5 px); không có cụm -> chính GT."""
    out = gt[["x", "y"]].to_numpy(float).copy(); by = {f: g for f, g in clus.groupby("image_filename")}; n_multi = 0
    for f, ii in gt.groupby("image_filename").indices.items():
        g = by.get(f) if f in by else by.get(f.replace(".png", ""))
        if g is None:
            continue
        pts = g[["nucleus_x", "nucleus_y"]].to_numpy(float) * 10.24; cid = g.cluster_idx.to_numpy()
        d, j = cKDTree(pts).query(gt.loc[gt.index[ii], ["x", "y"]].to_numpy(float))
        for k, (dd, jj) in enumerate(zip(d, j)):
            if dd <= 0.5:
                m = cid == cid[jj]
                if m.sum() > 1:
                    out[ii[k]] = pts[m].mean(0); n_multi += 1
    return out, n_multi


def directional(img, H, xy, nuc):
    """Đặc trưng có HƯỚNG (cần cho hồi quy dx, dy): tâm khối hematoxylin quanh điểm (r 8/12/20), gradient TB r 12, tâm nhân gần nhất."""
    hh, ww = H.shape; gy, gx = np.gradient(ndi.gaussian_filter(H, 1.0)); F = []
    for x, y in xy:
        xi, yi = int(round(x)), int(round(y)); row = []
        for r in (8, 12, 20):
            y0, y1, x0, x1 = max(yi - r, 0), min(yi + r + 1, hh), max(xi - r, 0), min(xi + r + 1, ww)
            w = np.clip(H[y0:y1, x0:x1] - np.percentile(H[y0:y1, x0:x1], 30), 0, None) + 1e-6
            yy, xx = np.mgrid[y0:y1, x0:x1]; row += [(w * xx).sum() / w.sum() - x, (w * yy).sum() / w.sum() - y]
        y0, y1, x0, x1 = max(yi - 12, 0), min(yi + 13, hh), max(xi - 12, 0), min(xi + 13, ww)
        row += [gx[y0:y1, x0:x1].mean(), gy[y0:y1, x0:x1].mean()]; F.append(row)
    F = np.asarray(F, np.float32)
    if nuc is not None and len(nuc):
        d, j = cKDTree(nuc[:, :2]).query(xy); N = np.c_[nuc[j, 0] - xy[:, 0], nuc[j, 1] - xy[:, 1], d, nuc[j, 2]].astype(np.float32)
        N[d > 25, :2] = 0
    else:
        N = np.full((len(xy), 4), np.nan, np.float32)
    return np.c_[F, N]


def feats_image(f, xy, nuc):
    from skimage.color import rgb2hed
    img = load_image(f); H = np.clip(rgb2hed(img)[..., 0], 0, None).astype(np.float32)
    t = np.nan_to_num(scalar_features(img, xy)[66], nan=0, posinf=0, neginf=0)
    return np.c_[t, directional(img, H, xy, nuc)]


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier as HGBC, HistGradientBoostingRegressor as HGBR
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    t0 = time.time(); od = OUT / "rtdetr_post"; od.mkdir(parents=True, exist_ok=True)
    P = pd.read_csv(WORK / "stage4" / f"pred_{BASE}.csv"); det = ~P.source_gt.astype(bool).to_numpy()
    nuc = pd.read_csv(WORK / "nuclei.csv"); NB = {f: g[["cx", "cy", "area"]].to_numpy(float) for f, g in nuc.groupby("image_filename")}
    fc = od / "feats.npy"; ok = np.zeros(len(P), bool)
    if fc.exists():
        X = np.load(fc); ok = ~np.isnan(X[:, 0])
    else:
        X = np.full((len(P), 66 + 8 + 4), np.nan, np.float32); groups = list(P[det].groupby("image_filename").indices.items())   # Tier66 + hướng 8 + nhân gần nhất 4

        def job(item):
            f, ii = item; ii = np.flatnonzero(det)[ii]
            try:
                return ii, feats_image(f, P.loc[ii, ["x", "y"]].to_numpy(float), NB.get(f))
            except (KeyError, FileNotFoundError):                            # ảnh test sơ bộ không có trên Kaggle
                return ii, None
        with ThreadPoolExecutor(8) as ex:
            for k, (ii, F) in enumerate(ex.map(job, groups)):
                if F is not None:
                    X[ii] = F
                if (k + 1) % 50 == 0:
                    print(f"[post] đặc trưng {k + 1}/{len(groups)} ảnh ({(time.time() - t0) / 60:.1f} phút)", flush=True)
        np.save(fc, X); ok = ~np.isnan(X[:, 0])
    lp = P[[f"logit_{c}" for c in range(len(CLASSES))]].to_numpy(float); ds = np.clip(P.det_score.to_numpy(float), 1e-6, 1 - 1e-6); pl = np.clip(P.plab.to_numpy(float), 1e-6, 1 - 1e-6)
    XA = np.c_[X, np.log(ds / (1 - ds)), np.log(pl / (1 - pl)), lp, lp.max(1)]
    # nhãn val: ghép detection <-> GT (Hungarian <= 15 px, toạ độ hình học) + đích trung bình bác sĩ
    ann = load_annotations(); gv = ann[ann.split == "val"].reset_index(drop=True); clus = reader_clusters(od)
    cons_lab, n_multi = consensus(gv, clus); cons = to_geom(cons_lab); gxy = to_geom(gv[["x", "y"]].to_numpy(float))
    print(f"[post] {len(gv)} GT val, {n_multi} có >= 2 bác sĩ | trung bình bác sĩ cách GT: trung vị {np.median(np.hypot(*(cons - gxy).T)[np.hypot(*(cons - gxy).T) > 0]):.2f} px", flush=True)
    val = (P.split == "val").to_numpy() & det & ok; y = np.zeros(len(P), int); tc = np.full((len(P), 2), np.nan); tg = np.full((len(P), 2), np.nan)
    for f, ii in P[val].groupby("image_filename").indices.items():
        ii = np.flatnonzero(val)[ii]; gi = np.flatnonzero(gv.image_filename.to_numpy() == f)
        if not len(gi):
            continue
        d = cdist(P.loc[ii, ["x", "y"]].to_numpy(float), gxy[gi]); r, c = linear_sum_assignment(np.where(d <= 15, d, 1e6)); m = d[r, c] <= 15
        y[ii[r[m]]] = 1; xy = P.loc[ii[r[m]], ["x", "y"]].to_numpy(float); tc[ii[r[m]]] = cons[gi[c[m]]] - xy; tg[ii[r[m]]] = gxy[gi[c[m]]] - xy
    vi = np.flatnonzero(val); grp = P.image_filename.to_numpy()[vi]; grp = np.array([slide_of(g) for g in grp])
    print(f"[post] val: {len(vi)} detection, {y[vi].sum()} khớp GT | lệch tâm hiện tại tới GT: trung vị {np.nanmedian(np.hypot(*tg[vi].T)):.2f} px, "
          f"tới trung bình bác sĩ {np.nanmedian(np.hypot(*tc[vi].T)):.2f} px ({(time.time() - t0) / 60:.1f} phút)", flush=True)
    q = np.full(len(P), np.nan); mv = {"c": np.zeros((len(P), 2)), "g": np.zeros((len(P), 2))}
    clf = lambda: HGBC(max_depth=4, max_iter=300, learning_rate=0.05, min_samples_leaf=50, random_state=0)
    reg = lambda: HGBR(max_depth=4, max_iter=300, learning_rate=0.05, min_samples_leaf=30, loss="absolute_error", random_state=0)
    for tr, te in GroupKFold(5).split(vi, y[vi], grp):
        a, b = vi[tr], vi[te]; q[b] = clf().fit(XA[a], y[a]).predict_proba(XA[b])[:, 1]
        for k, T in (("c", tc), ("g", tg)):
            ma = a[y[a] == 1]
            mv[k][b] = np.c_[reg().fit(XA[ma], T[ma, 0]).predict(XA[b]), reg().fit(XA[ma], T[ma, 1]).predict(XA[b])]
    print(f"[post] Objectness OOF val: AUC 'khớp GT' det {roc_auc_score(y[vi], ds[vi]):.4f} | det^1.25·p_tb {roc_auc_score(y[vi], 1.25 * np.log(ds[vi]) + np.log(pl[vi])):.4f} | q {roc_auc_score(y[vi], q[vi]):.4f}", flush=True)
    for k, T in (("c", tc), ("g", tg)):
        m = vi[y[vi] == 1]; e0 = np.hypot(*tg[m].T); e1 = np.hypot(*(tg[m] - np.clip(mv[k][m], -20, 20)).T)
        print(f"[post] MeanHead '{k}' OOF val: lệch tâm tới GT trung vị {np.median(e0):.2f} -> {np.median(e1):.2f} px | TB {e0.mean():.2f} -> {e1.mean():.2f}", flush=True)
    te_ = (P.split == "test").to_numpy() & det & ok                       # test / final: học trên cả val
    if te_.any():
        q[te_] = clf().fit(XA[vi], y[vi]).predict_proba(XA[te_])[:, 1]
        for k, T in (("c", tc), ("g", tg)):
            ma = vi[y[vi] == 1]; mv[k][te_] = np.c_[reg().fit(XA[ma], T[ma, 0]).predict(XA[te_]), reg().fit(XA[ma], T[ma, 1]).predict(XA[te_])]
    has = ~np.isnan(q)
    for sfx, use_q, mk in (("pq", 1, None), ("pmc", 0, "c"), ("pmg", 0, "g"), ("pqmc", 1, "c")):
        Q = P.copy()
        if use_q:
            Q.loc[has, "det_score"] = q[has]
        if mk:
            d = mv[mk]; n = np.hypot(*d.T); s = np.minimum(1, 20 / np.maximum(n, 1e-6)); Q["x"] = P.x + d[:, 0] * s; Q["y"] = P.y + d[:, 1] * s
        Q.to_csv(WORK / "stage4" / f"pred_{BASE}_{sfx}.csv", index=False, float_format="%.6f")
    print(f"=== DONE ({(time.time() - t0) / 60:.1f} phút)", flush=True)


if __name__ == "__main__":
    main()
