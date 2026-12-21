"""T132 XẾP HẠNG THEO THÓI QUEN GÁN NHÃN = PU learning với giả định SAR (Bekker & Davis 2018/2020).
Bộ chấm coi tế bào thật KHÔNG được gán nhãn là FP -> điểm nộp nên là p(được gán nhãn lớp c | x) = p(c | tb, x) · p(tb, được gán | x).
v5 đã học p_tb (= plab) TỪ CROP. T132 chỉ học PHẦN NGỮ CẢNH mà crop không thấy (propensity e(x) của bác sĩ), dạng PHẦN DƯ trên log-odds v5:
    logit plab' = logit plab_v5 + w · f(x)        f = LightGBM nhị phân (nút có nhãn / không) với init_score = logit plab_v5 (OOF)
Đặc trưng f(x): KHÔNG điểm det, KHÔNG z, KHÔNG số nút (đều phụ thuộc detector: RT-DETR train in-sample, Co-DETR đã thấy train+val -> bài học #18).
    chỉ từ nhân CellposeSAM + vị trí: P0–P3 (Voronoi, khoảng cách nhân gần nhất, Voronoi − trung vị ảnh, log số nhân ảnh), A0–A3 (diện tích nhân / trung vị ảnh,
    log trung vị, số nhân trong 50 / 100 px), B (hình thái nhân), khoảng cách tới mép ảnh.
Biến thể so sánh:  prop_w   : phần dư propensity ở trên, w ∈ --w
                   bud_b    : chỉ 'ngân sách ảnh' (T103: ảnh đông -> bác sĩ gán tỉ lệ thấp hơn): plab' = plab · exp(−b · (log số nhân ảnh − trung vị))
Chấm: CV mAP có det (fold_map, α 1.25, γ 1, top-8, dedup 8, box 100) trên OOF v6 (t90 --save_oof, trung bình các seed) theo 5 fold slide; so với w = 0.
Ghi: stage4/pred_<v6>_<biến thể>.csv (chỉ đổi cột plab của detection val/test) cho t51.
"""
# THƯ VIỆN (xếp hạng theo thói quen gán nhãn, thí nghiệm)
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage2"))
from config import WORK, OUT, N_FOLDS, ANN_DIR   # noqa: E402
from t76_gnn_context import aligned, root, BG   # noqa: E402
from t74_gnn_dedup import fold_map   # noqa: E402
from t90_group_tree import ctx_feats, policy_feats   # noqa: E402

RES = OUT / "t132_propensity"


# Đổi sang logit.
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


# Sigmoid.
def sig(x):
    return 1 / (1 + np.exp(-x))


# Đặc trưng ngữ cảnh.
def feats(K, D):
    M = np.load(D / "morph.npy").astype(np.float32); A = ctx_feats(K, M); P = policy_feats(K, D / "t90_policy.npy")
    xy = K[["x", "y"]].to_numpy(float); bd = np.minimum(xy, 1024 - xy).min(1, keepdims=True)
    X = np.concatenate([P[:, :4], A[:, :4], M, np.log1p(np.clip(bd, 0, None))], 1).astype(np.float32)
    names = ["vor", "nn_nuc", "vor_rel", "log_nuc_img", "area_rel", "log_med_area", "nuc50", "nuc100"] + [f"B{i}" for i in range(M.shape[1])] + ["log_border"]
    return X, names, P[:, 3]


# Train mô hình cây LightGBM.
def fit(X, y, off, seed):
    import lightgbm as lgb
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           reg_lambda=5.0, random_state=seed, verbose=-1)
    return m.fit(X, y, init_score=off)


# Tính AUC.
def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s)


# Ghép xác suất lớp và xác suất được gán nhãn.
def joint(Pc, plab):
    return np.concatenate([Pc * plab[:, None], (1 - plab)[:, None]], 1)


# Ghi dự đoán.
def write(a, name, Ke, plab_new):
    D = root(a); full = pd.read_csv(WORK / "stage4" / f"pred_{a.v6}.csv"); mem = pd.read_csv(D / "members.csv")
    pos = pd.Series(np.arange(len(Ke)), index=Ke.node_id.to_numpy()); ri = pd.Series(np.arange(len(full)), index=full.node_id.to_numpy())[mem.node_id.to_numpy()].to_numpy()
    pl = full.plab.to_numpy().copy(); pl[ri] = plab_new[pos[mem.keeper.to_numpy()].to_numpy()]; full["plab"] = np.clip(pl, 1e-6, 1)
    dst = WORK / "stage4" / f"pred_{a.v6}_{name}.csv"; full.to_csv(dst, index=False, float_format="%.5f"); print(f"   -> {dst.name}", flush=True)


# Chương trình chính.
def main(a):
    D = root(a); K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum()); Kt, Ke = K.iloc[:nt].reset_index(drop=True), K.iloc[nt:].reset_index(drop=True)
    X, names, lognuc = feats(K, D); Xt, Xe = X[:nt], X[nt:]; fold = Kt.fold.to_numpy(); y = (Kt.Y.to_numpy() < BG).astype(int)
    dt = aligned(a.oof, Kt, ["train"]); o_t = logit(dt.plab.to_numpy())
    O = [pd.read_csv(WORK / "stage4" / f"oof_t90_flat_allR{s}.csv") for s in a.oof_v6]
    assert all((o.node_id.to_numpy() == Kt.node_id.to_numpy()).all() for o in O), "OOF v6 lệch thứ tự nút"
    J = np.mean([o[[f"v6_{c}" for c in range(BG + 1)]].to_numpy() for o in O], 0); Pc_t = J[:, :BG] / np.clip(J[:, :BG].sum(1, keepdims=True), 1e-8, None)
    print(f"nút train {nt} (có nhãn {y.mean():.1%}), val/test {len(Ke)} | {len(names)} đặc trưng propensity | OOF v6 từ {len(O)} seed", flush=True)
    ann = pd.read_csv(ANN_DIR / "train.csv")[["image_filename", "x", "y", "width", "height", "class"]]
    # CV: f(x) học trên 4 fold (init = logit plab v5 OOF), dự đoán phần dư trên fold giữ lại
    F = np.zeros(nt); med_nuc = np.nanmedian(lognuc[:nt])
    for g in range(N_FOLDS):
        tr, h = fold != g, fold == g
        F[h] = np.mean([fit(Xt[tr], y[tr], o_t[tr], s).predict(Xt[h], raw_score=True) for s in range(a.n_seed)], 0)
    print(f"AUC (có nhãn vs không, nút train OOF): plab v5 {auc(y, o_t):.4f} -> v5 + propensity {auc(y, o_t + F):.4f} | chỉ ngữ cảnh {auc(y, F):.4f}", flush=True)
    for g in range(N_FOLDS):
        h = fold == g; print(f"   fold {g}: AUC {auc(y[h], o_t[h]):.4f} -> {auc(y[h], o_t[h] + F[h]):.4f}", flush=True)
    variants = [(f"prop_w{w:g}", lambda w=w: sig(o_t + w * F)) for w in a.w] + [(f"bud_b{b:g}", lambda b=b: np.clip(sig(o_t) * np.exp(-b * np.nan_to_num(lognuc[:nt] - med_nuc)), 1e-6, 1)) for b in a.b]
    cvd = {g: (np.flatnonzero(fold == g)) for g in range(N_FOLDS)}; cvg = {g: ann[ann.image_filename.isin(set(Kt.image_filename[cvd[g]]))] for g in range(N_FOLDS)}
    base = [fold_map(dt.iloc[cvd[g]].reset_index(drop=True), joint(Pc_t[cvd[g]], sig(o_t[cvd[g]])), cvg[g], a) for g in range(N_FOLDS)]
    print(f"CV mAP có det, OOF v6 + plab v5 (mốc): {np.mean(base):.4f} [{' '.join(f'{x:.4f}' for x in base)}]", flush=True)
    rows = []
    for nm, fn in variants:
        pl = fn(); m = [fold_map(dt.iloc[cvd[g]].reset_index(drop=True), joint(Pc_t[cvd[g]], pl[cvd[g]]), cvg[g], a) for g in range(N_FOLDS)]; d = np.array(m) - np.array(base)
        rows.append(dict(bien_the=nm, cv=np.mean(m), dCV=d.mean(), fold_duong=f"{int((d > 0).sum())}/{N_FOLDS}", **{f"f{g}": d[g] for g in range(N_FOLDS)}))
        print(f"== {nm}: CV {np.mean(m):.4f} ({d.mean():+.4f}, {rows[-1]['fold_duong']} fold dương) [{' '.join(f'{x:+.4f}' for x in d)}]", flush=True)
    T = pd.DataFrame(rows); RES.mkdir(parents=True, exist_ok=True); T.to_csv(RES / f"cv_{a.v6}.csv", index=False, float_format="%.5f")
    print("\n" + T.sort_values("dCV", ascending=False).round(4).to_string(index=False), flush=True)
    # mức quan trọng đặc trưng của f trên toàn train (gain)
    full = [fit(Xt, y, o_t, s) for s in range(a.n_seed)]; imp = np.mean([m.booster_.feature_importance("gain") for m in full], 0)
    print("đặc trưng propensity quan trọng nhất (gain %): " + ", ".join(f"{names[i]} {100 * imp[i] / imp.sum():.0f}" for i in np.argsort(-imp)[:8]), flush=True)
    # áp lên val/test (plab của pred v6), ghi file cho t51
    de = aligned(a.v6, Ke, sorted(Ke.split.unique())); o_e = logit(de.plab.to_numpy()); F_e = np.mean([m.predict(Xe, raw_score=True) for m in full], 0)
    for nm, _ in variants:
        if nm.startswith("prop_w"):
            w = float(nm[6:]); pl = sig(o_e + w * F_e)
        else:
            b = float(nm[5:]); pl = np.clip(sig(o_e) * np.exp(-b * np.nan_to_num(lognuc[nt:] - med_nuc)), 1e-6, 1)
        if nm in a.write_only or not a.write_only:
            write(a, nm, Ke, pl)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default="ms_bgC"); ap.add_argument("--oof", default="MS_bg_oofall")
    ap.add_argument("--v6", default="MS_bgC_t90_flat_allR_lgbm_mean", help="pred v6 val/test để đổi plab")
    ap.add_argument("--oof_v6", nargs="+", default=[f"_prop_s{s}" for s in range(5)], help="hậu tố stage4/oof_t90_flat_allR<hậu tố>.csv (t90 --save_oof)")
    ap.add_argument("--w", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0]); ap.add_argument("--b", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    ap.add_argument("--n_seed", type=int, default=3); ap.add_argument("--alpha", type=float, default=1.25)
    ap.add_argument("--write_only", nargs="*", default=[], help="chỉ ghi các biến thể này (mặc định ghi tất cả)")
    main(ap.parse_args())
