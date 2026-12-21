"""T134 Chấm lại điểm DETECTION (objectness) kiểu post-processing Center-DETR của đội Yan Kong (tier66), học trên VAL SẠCH của detector top1.
Ý: det của detector chưa biết "ô này có được bác sĩ gán nhãn không" theo ngữ cảnh ảnh; Kong học BCE "điểm trúng GT ≤ 15 px" từ det + đặc trưng ảnh.
Khác Kong: (1) không cần feature neck của detector (GPU) -> dùng det + p_tb / xác suất lớp v6 + ngữ cảnh điểm + Tier66 (CPU);
(2) detector top1 CHỈ train trên train -> nút val là out-of-sample như test -> học trên val, chia 5 fold THEO ẢNH (OOF cho val, TB 5 model cho test/final).
Kèm ORACLE định vị (--oracle): đặt nút val trúng GT về đúng tâm GT -> trần lợi ích của phần "mean offset" của Kong.
Ghi stage4/pred_<pred>_obj.csv (det := s), pred_<pred>_objg.csv (det := √(det·s)), [pred_<pred>_orxy.csv]. Rồi t51 như thường (γ, α quét).
Chạy:  python -u src/stage3/t134_objectness.py --pred MS_bgT1_t90_flat_allR_lgbmT1_mean --tier66 --oracle
"""
# THƯ VIỆN (chấm lại điểm detection, bản cũ, bản cuối không dùng)
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import WORK, ANN_DIR, CLASSES, FINAL_IMG_DIR, image_path, to_label, to_geom   # noqa: E402

NC = len(CLASSES)


# Đường dẫn ảnh.
def img_file(name, split):
    return FINAL_IMG_DIR / name if split == "final" else image_path(name)


# Ghép detection với nhãn thật.
def match(df, gt, r=15.0):
    """Hungarian ≤ r px theo từng ảnh (toạ độ nhãn). Trả y (0/1) và toạ độ GT khớp (nhãn) cho từng dòng."""
    y = np.zeros(len(df), np.int8); gxy = np.full((len(df), 2), np.nan)
    G = {n: g[["x", "y"]].to_numpy(float) for n, g in gt.groupby("image_filename")}
    lab = to_label(df[["x", "y"]].to_numpy(float))
    for n, idx in df.groupby("image_filename").indices.items():
        if n not in G:
            continue
        d = cdist(lab[idx], G[n]); i, j = linear_sum_assignment(np.where(d <= r, d, 1e6)); ok = d[i, j] <= r
        y[idx[i[ok]]] = 1; gxy[idx[i[ok]]] = G[n][j[ok]]
    return y, gxy


# Đặc trưng của mỗi điểm.
def point_feats(df, P):
    """det, p_tb, xác suất lớp v6, ngữ cảnh điểm trong ảnh (không dùng nhãn)."""
    det = np.clip(df.det_score.to_numpy(float), 1e-6, 1); pl = np.clip(df.plab.to_numpy(float), 1e-6, 1 - 1e-6)
    ent = -(P * np.log(np.clip(P, 1e-12, 1))).sum(1)
    F = {"log_det": np.log(det), "logit_plab": np.log(pl / (1 - pl)), "pmax": P.max(1), "ent": ent, **{f"p_{c}": P[:, i] for i, c in enumerate(CLASSES)}}
    for k in ["n_img", "rank", "det_rel", "det_med", "nb25", "nb50", "nb100", "nb150", "d_higher", "d_nn", "det_nn25", "border"]:
        F[k] = np.zeros(len(df))
    xy = df[["x", "y"]].to_numpy(float)
    for _, idx in df.groupby("image_filename").indices.items():
        d_ = det[idx]; q = xy[idx]; t = cKDTree(q); n = len(idx)
        F["n_img"][idx] = n; F["rank"][idx] = (np.argsort(np.argsort(-d_)) + 1) / n
        F["det_rel"][idx] = d_ / d_.max(); F["det_med"][idx] = d_ / np.median(d_)
        for r in (25, 50, 100, 150):
            F[f"nb{r}"][idx] = np.array([len(v) - 1 for v in t.query_ball_point(q, r)])
        dd, jj = t.query(q, k=min(n, 2)) if n > 1 else (np.full((1, 2), 999.0), np.zeros((1, 2), int))
        F["d_nn"][idx] = dd[:, 1] if n > 1 else 999
        F["det_nn25"][idx] = np.where(dd[:, 1] <= 25, d_[jj[:, 1]], 0) if n > 1 else 0
        hi = np.full(n, 999.0)                                                 # khoảng cách tới điểm có det CAO HƠN gần nhất (dấu hiệu bản trùng)
        o = np.argsort(-d_)
        for a in range(1, n):
            hi[o[a]] = np.sqrt(((q[o[:a]] - q[o[a]]) ** 2).sum(1)).min()
        F["d_higher"][idx] = hi
        F["border"][idx] = np.minimum(q, 1024 - q).min(1)
    return pd.DataFrame(F)


# 66 đặc trưng màu và kết cấu quanh điểm.
def tier66(df, workers):
    from tier66_kong import scalar_features
    out = np.zeros((len(df), 66), np.float32)

    def one(item):
        (n, s), idx = item
        with Image.open(img_file(n, s)) as im:
            a = np.asarray(im.convert("RGB"))
        return idx, scalar_features(a, df.iloc[idx][["x", "y"]].to_numpy(float))[66]
    with ThreadPoolExecutor(workers) as ex:
        for k, (idx, v) in enumerate(ex.map(one, df.groupby(["image_filename", "split"]).indices.items())):
            out[idx] = np.nan_to_num(v, nan=0, posinf=0, neginf=0)
            if k % 50 == 0:
                print(f"   tier66 {k} ảnh", flush=True)
    return pd.DataFrame(out, columns=[f"t66_{i}" for i in range(66)])


# Mô hình LightGBM.
def lgbm(seed):
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.7, reg_lambda=1.0, random_state=seed, verbose=-1)


# Chương trình chính: học 'điểm này có được gán nhãn không' rồi chấm lại.
def main(a):
    t0 = time.time(); st = WORK / "stage4"; raw = pd.read_csv(st / f"pred_{a.pred}.csv")
    keep = ~raw.source_gt.to_numpy().astype(bool); df = raw[keep].reset_index(drop=True)
    L = df[[f"logit_{c}" for c in range(NC)]].to_numpy(float); P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    vm = (df.split == "val").to_numpy(); gt = pd.read_csv(ANN_DIR / "val.csv")
    y, gxy = match(df[vm].reset_index(drop=True), gt); print(f"val: {vm.sum()} nút, {y.sum()} trúng GT ({y.mean():.1%}), GT {len(gt)} -> recall nút {y.sum() / len(gt):.3f}", flush=True)
    X = point_feats(df, P)
    if a.tier66:
        print("== Tier66 (CPU)", flush=True); X = pd.concat([X, tier66(df, a.workers)], axis=1)
    sets = {"det_plab": ["log_det", "logit_plab"], "khong_t66": [c for c in X if not c.startswith("t66_")], "day_du": list(X)}
    sets = {k: v for k, v in sets.items() if a.tier66 or k != "day_du"}
    if a.nuclick:                                                           # ý thầy: đặc trưng nhân từ NuClick (point prompt tại nút detector)
        from nuclick_feats import nuclick_features
        from config import load_mask
        print(f"== NuClick (scale {a.nc_scales}, jitter {a.nc_jitter} px)", flush=True)
        NCF = nuclick_features(df, img_file, a.nuclick, tuple(a.nc_scales), a.nc_jitter, dev=a.nc_device, load_mask=load_mask,
                               cache=WORK / f"t134_nc_{a.pred}_s{'_'.join(f'{s:g}' for s in a.nc_scales)}.csv")
        X = pd.concat([X, NCF], axis=1); ncc = list(NCF)
        sets["khong_t66_nc"] = sets["khong_t66"] + ncc
        if a.tier66:
            sets["day_du_nc"] = sets["day_du"] + ncc
        a.write_set = a.write_set or ("day_du_nc" if a.tier66 else "khong_t66_nc")
    Xv, Xo = X[vm].reset_index(drop=True), X[~vm].reset_index(drop=True)
    imgs = df[vm].image_filename.to_numpy(); u = np.unique(imgs); rng = np.random.default_rng(0); fold_of = dict(zip(u, rng.permutation(len(u)) % a.folds)); fv = np.array([fold_of[n] for n in imgs])
    base = np.log(np.clip(df[vm].det_score.to_numpy(), 1e-6, 1)) * a.alpha + np.log(np.clip(df[vm].plab.to_numpy(), 1e-6, 1)) * a.gamma
    print(f"\nAUC / AP nút val (y = trúng GT ≤ 15 px), OOF {a.folds} fold theo ảnh:", flush=True)
    for nm, s in [("det", df[vm].det_score.to_numpy()), ("plab", df[vm].plab.to_numpy()), (f"det^{a.alpha}·plab^{a.gamma} (t51 hiện tại)", base)]:
        print(f"  {nm:32s} AUC {roc_auc_score(y, s):.4f} | AP {average_precision_score(y, s):.4f}", flush=True)
    for c in [c for c in X if c.startswith("nc_")]:                           # từng đặc trưng NuClick riêng lẻ (AUC < .5 = chiều ngược)
        v = Xv[c].fillna(Xv[c].median()).to_numpy()
        print(f"  {c:32s} AUC {roc_auc_score(y, v):.4f} | TB trúng {np.nanmean(Xv[c][y == 1]):.3f} vs trượt {np.nanmean(Xv[c][y == 0]):.3f}", flush=True)
    best = None
    for nm, cols in sets.items():
        oof = np.zeros(vm.sum()); te = np.zeros((~vm).sum())
        for f in range(a.folds):
            tr = fv != f
            for sd in range(a.seeds):
                m = lgbm(sd).fit(Xv.loc[tr, cols], y[tr]); oof[~tr] += m.predict_proba(Xv.loc[~tr, cols])[:, 1] / a.seeds
                te += m.predict_proba(Xo[cols])[:, 1] / (a.seeds * a.folds)
        auc, ap = roc_auc_score(y, oof), average_precision_score(y, oof)
        print(f"  học [{nm}] ({len(cols)} đặc trưng){'':6s} AUC {auc:.4f} | AP {ap:.4f}", flush=True)
        if nm == a.write_set or (a.write_set == "" and (best is None or ap > best[0])):
            best = (ap, nm, oof, te)
    _, nm, oof, te = best; print(f"-> ghi điểm của [{nm}]", flush=True)
    s = np.zeros(len(df)); s[vm] = oof; s[~vm] = te; s = np.clip(s, 1e-4, 1)
    full = np.zeros(len(raw)); full[keep] = s; full[~keep] = raw.det_score.to_numpy()[~keep]
    for tag, v in (("obj" + a.out_tag, full), ("objg" + a.out_tag, np.sqrt(np.clip(raw.det_score.to_numpy(), 1e-6, 1) * full))):
        o = raw.copy(); o["det_score"] = v; o.to_csv(st / f"pred_{a.pred}_{tag}.csv", index=False, float_format="%.5f")
        print(f"-> pred_{a.pred}_{tag}.csv", flush=True)
    if a.oracle:                                                               # trần định vị: nút val trúng GT -> đúng tâm GT (toạ độ hình học)
        o = raw.copy(); ridx = np.flatnonzero(keep)[np.flatnonzero(vm)]; hit = y == 1
        g = to_geom(gxy[hit]); o.loc[ridx[hit], "x"] = g[:, 0]; o.loc[ridx[hit], "y"] = g[:, 1]
        dxy = np.sqrt(((to_label(df[vm][["x", "y"]].to_numpy(float))[hit] - gxy[hit]) ** 2).sum(1))
        print(f"lệch tâm nút trúng GT (px): TB {dxy.mean():.2f} | trung vị {np.median(dxy):.2f} | p90 {np.percentile(dxy, 90):.2f} | > 5 px {np.mean(dxy > 5):.1%}", flush=True)
        o.to_csv(st / f"pred_{a.pred}_orxy.csv", index=False, float_format="%.5f"); print(f"-> pred_{a.pred}_orxy.csv (CHỈ để đo trần trên val)", flush=True)
    print(f"xong {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True); ap.add_argument("--tier66", action="store_true"); ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=1.25); ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--nuclick", default="", help="thư mục bundle NuClick -> thêm đặc trưng nhân nc_* (ghi _obj_nc / _objg_nc, không đè bản cũ)")
    ap.add_argument("--nc_scales", type=float, nargs="+", default=[0.5]); ap.add_argument("--nc_jitter", type=float, default=6.0)
    ap.add_argument("--nc_device", default="cuda"); ap.add_argument("--out_tag", default=None, help="hậu tố file ra (mặc định '' hoặc '_nc' khi --nuclick)")
    ap.add_argument("--write_set", default="", help="bộ đặc trưng để ghi (det_plab / khong_t66 / day_du); rỗng = AP OOF cao nhất")
    a = ap.parse_args(); a.out_tag = ("_nc" if a.nuclick else "") if a.out_tag is None else a.out_tag
    main(a)
