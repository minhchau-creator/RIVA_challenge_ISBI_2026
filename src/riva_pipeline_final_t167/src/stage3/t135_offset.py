"""T135 DỜI TÂM detection (phần "mean offset" của post-processing Center-DETR, đội Yan Kong) — bản CPU, học trên VAL SẠCH của detector top1.
Lý do (T134 2026-12-04): oracle đặt nút trúng GT về đúng tâm GT: val .2378 -> .3077 (+.07); lệch tâm trung vị 4.4 px (box 100 px -> hỏng IoU .85–.95).
Kong học (dx, dy) từ feature neck của detector (GPU). Ở đây: đặc trưng CÓ HƯỚNG lấy từ ảnh quanh điểm (tâm khối kênh hematoxylin / độ tối
ở nhiều bán kính, đỉnh làm mượt, nhân CellposeSAM gần nhất nếu có) + det, khoảng cách mép, hướng láng giềng -> LightGBM hồi quy dx, dy
(5 fold THEO ẢNH trên nút val trúng GT; OOF cho val, TB 5 model cho test/final). Đích = GT (toạ độ nhãn) − nút.
Ghi stage4/pred_<pred>_offc.csv (chỉ dời hằng số = trung vị), pred_<pred>_off.csv (dời học được), pred_<pred>_off50.csv (một nửa độ dời).
Chạy:  python -u src/stage3/t135_offset.py --pred MS_bgT1_t90_flat_allR_lgbmT1_mean
"""
# THƯ VIỆN (dời tâm bằng đặc trưng thủ công, thí nghiệm)
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import WORK, ANN_DIR, to_label   # noqa: E402
from t134_objectness import match, img_file   # noqa: E402
from tier66_kong import color_maps   # noqa: E402

RADII = (6, 10, 14, 20, 28)


# Các toạ độ trong hình tròn.
def disk(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]; m = x * x + y * y <= r * r; return x[m], y[m]


DISKS = {r: disk(r) for r in RADII}


# Đặc trưng có hướng quanh mỗi điểm.
def img_feats(arr, xy):
    """Đặc trưng có hướng quanh mỗi điểm (toạ độ ảnh = hình học)."""
    maps = color_maps(arr); H, D = maps[:, :, 0], maps[:, :, 1]; Hs = {s: gaussian_filter(H, s) for s in (2, 4)}
    h, w = H.shape; out = []
    for x0, y0 in np.rint(xy).astype(int):
        f = []
        for m in (H, D):
            for r in RADII:
                dx, dy = DISKS[r]; xs, ys = x0 + dx, y0 + dy; ok = (xs >= 0) & (ys >= 0) & (xs < w) & (ys < h)
                v = m[ys[ok], xs[ok]]
                if len(v) < 5:
                    f += [0, 0, 0]; continue
                wt = np.maximum(v - np.median(v), 0) + 1e-6
                f += [(wt * dx[ok]).sum() / wt.sum(), (wt * dy[ok]).sum() / wt.sum(), v.mean()]
        for s, g in Hs.items():                                                # đỉnh của H làm mượt trong 12 px
            dx, dy = DISKS[14]; xs, ys = x0 + dx, y0 + dy; ok = (xs >= 0) & (ys >= 0) & (xs < w) & (ys < h)
            if ok.sum() < 5:
                f += [0, 0]; continue
            k = np.argmax(g[ys[ok], xs[ok]]); f += [dx[ok][k], dy[ok][k]]
        f += [x0, y0, w - x0, h - y0]
        out.append(f)
    return np.asarray(out, np.float32)


# Tên các cột đặc trưng.
def names():
    n = [f"{m}_{k}{r}" for m in ("H", "D") for r in RADII for k in ("mx", "my", "mean")]
    return n + ["pk2x", "pk2y", "pk4x", "pk4y", "bx0", "by0", "bx1", "by1"]


# Tính cho mọi ảnh.
def all_img_feats(df, workers):
    out = np.zeros((len(df), len(names())), np.float32)

    def one(item):
        (n, s), idx = item
        with Image.open(img_file(n, s)) as im:
            a = np.asarray(im.convert("RGB"))
        return idx, img_feats(a, df.iloc[idx][["x", "y"]].to_numpy(float))
    with ThreadPoolExecutor(workers) as ex:
        for k, (idx, v) in enumerate(ex.map(one, df.groupby(["image_filename", "split"]).indices.items())):
            out[idx] = v
            if k % 50 == 0:
                print(f"   đặc trưng ảnh: {k} ảnh", flush=True)
    return pd.DataFrame(out, columns=names())


# Các đặc trưng khác.
def other_feats(df):
    F = {"log_det": np.log(np.clip(df.det_score.to_numpy(float), 1e-6, 1))}
    for k in ("nn_dx", "nn_dy", "nn_d", "nuc_dx", "nuc_dy", "nuc_d", "nuc_area"):
        F[k] = np.full(len(df), np.nan)
    xy = df[["x", "y"]].to_numpy(float)
    for _, idx in df.groupby("image_filename").indices.items():
        if len(idx) > 1:
            d, j = cKDTree(xy[idx]).query(xy[idx], k=2); v = xy[idx][j[:, 1]] - xy[idx]
            F["nn_dx"][idx], F["nn_dy"][idx], F["nn_d"][idx] = v[:, 0], v[:, 1], d[:, 1]
    p = WORK / "nuclei.csv"
    if p.exists():                                                             # nhân CellposeSAM gần nhất (nếu ảnh có trong nuclei.csv)
        nuc = pd.read_csv(p, usecols=["image_filename", "cx", "cy", "area"]); by = {n: g for n, g in nuc.groupby("image_filename")}; hit = 0
        for n, idx in df.groupby("image_filename").indices.items():
            if n not in by:
                continue
            g = by[n]; d, j = cKDTree(g[["cx", "cy"]].to_numpy()).query(xy[idx]); v = g[["cx", "cy"]].to_numpy()[j] - xy[idx]; ok = d <= 25
            F["nuc_dx"][idx[ok]], F["nuc_dy"][idx[ok]], F["nuc_d"][idx[ok]], F["nuc_area"][idx[ok]] = v[ok, 0], v[ok, 1], d[ok], g.area.to_numpy()[j][ok]; hit += 1
        print(f"nuclei.csv: {hit}/{df.image_filename.nunique()} ảnh có nhân CellposeSAM", flush=True)
    return pd.DataFrame(F)


# Mô hình hồi quy độ lệch.
def reg(seed):
    import lightgbm as lgb
    return lgb.LGBMRegressor(objective="huber", alpha=3.0, n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=30,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=seed, verbose=-1)


# Chương trình chính.
def main(a):
    t0 = time.time(); st = WORK / "stage4"; raw = pd.read_csv(st / f"pred_{a.pred}.csv")
    keep = ~raw.source_gt.to_numpy().astype(bool); df = raw[keep].reset_index(drop=True); vm = (df.split == "val").to_numpy()
    dv = df[vm].reset_index(drop=True); y, gxy = match(dv, pd.read_csv(ANN_DIR / "val.csv")); hit = y == 1
    T = gxy[hit] - to_label(dv[["x", "y"]].to_numpy(float))[hit]; d0 = np.sqrt((T ** 2).sum(1))
    med = np.median(T, 0)
    print(f"val: {hit.sum()} nút trúng GT | dx TB {T[:, 0].mean():+.2f} trung vị {med[0]:+.2f} | dy TB {T[:, 1].mean():+.2f} trung vị {med[1]:+.2f} | |d| trung vị {np.median(d0):.2f}", flush=True)
    dd = dv.det_score.to_numpy()[hit]; q = np.quantile(dd, [1 / 3, 2 / 3])
    for nm, m in (("det thấp", dd < q[0]), ("det giữa", (dd >= q[0]) & (dd < q[1])), ("det cao", dd >= q[1])):
        print(f"   {nm}: |d| trung vị {np.median(d0[m]):.2f} | dx {np.median(T[m, 0]):+.2f} dy {np.median(T[m, 1]):+.2f}", flush=True)
    print(f"   sau dời hằng số: |d| trung vị {np.median(np.sqrt(((T - med) ** 2).sum(1))):.2f}", flush=True)
    print("== đặc trưng (CPU)", flush=True); X = pd.concat([all_img_feats(df, a.workers), other_feats(df)], axis=1)
    Xv, Xo = X[vm].reset_index(drop=True), X[~vm].reset_index(drop=True)
    imgs = dv.image_filename.to_numpy(); u = np.unique(imgs); fold_of = dict(zip(u, np.random.default_rng(0).permutation(len(u)) % a.folds)); fv = np.array([fold_of[n] for n in imgs])
    oof = np.zeros((len(dv), 2)); te = np.zeros((len(Xo), 2)); Xh = Xv[hit].reset_index(drop=True); fh = fv[hit]
    for f in range(a.folds):
        tr = fh != f
        for k in range(2):
            for sd in range(a.seeds):
                m = reg(sd).fit(Xh[tr], T[tr, k]); oof[fv == f, k] += m.predict(Xv[fv == f]) / a.seeds; te[:, k] += m.predict(Xo) / (a.seeds * a.folds)
    pr = oof[hit]; d1 = np.sqrt(((T - pr) ** 2).sum(1))
    r2 = [1 - ((T[:, k] - pr[:, k]) ** 2).sum() / ((T[:, k] - T[:, k].mean()) ** 2).sum() for k in range(2)]
    print(f"OOF trên nút trúng GT: R² dx {r2[0]:.3f} dy {r2[1]:.3f} | |d| trung vị {np.median(d0):.2f} -> {np.median(d1):.2f} | TB {d0.mean():.2f} -> {d1.mean():.2f} | ≤ 2.5 px {np.mean(d0 <= 2.5):.1%} -> {np.mean(d1 <= 2.5):.1%}", flush=True)
    sh = np.zeros((len(df), 2)); sh[vm] = oof; sh[~vm] = te
    n = np.linalg.norm(sh, axis=1, keepdims=True); sh = sh * np.minimum(1, a.max_shift / np.maximum(n, 1e-6))
    ridx = np.flatnonzero(keep)
    for tag, v in (("offc", np.broadcast_to(med, sh.shape)), ("off", sh), ("off50", 0.5 * sh)):
        o = raw.copy(); o.loc[ridx, "x"] = df.x.to_numpy() + v[:, 0]; o.loc[ridx, "y"] = df.y.to_numpy() + v[:, 1]
        o.to_csv(st / f"pred_{a.pred}_{tag}.csv", index=False, float_format="%.5f"); print(f"-> pred_{a.pred}_{tag}.csv", flush=True)
    print(f"xong {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True); ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--max_shift", type=float, default=12.0)
    main(ap.parse_args())
