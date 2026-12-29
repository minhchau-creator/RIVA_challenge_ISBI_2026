"""CỔNG: vector z của UNI2-h + LoRA (v5) có đủ thông tin cho các CẶP KHÓ không, hay head 9 lớp chưa khai thác hết?
Mỗi cặp (a, b): chỉ dùng tế bào đã ghép GT của 2 lớp đó (nút t76).
  v5     = log p_b − log p_a của head 9 lớp v5 (không train gì thêm)
  z      = logistic CHỈ train trên cặp đó, đầu vào z (chuẩn hoá -> PCA --pca chiều), C chọn theo CV giữ nguyên slide
  z+v5   = như trên, thêm điểm v5 làm 1 đặc trưng
Báo AUC: CV 5 fold theo slide trên train (z là OOF, tin cậy hơn vì ~100 slide) và val RIVA (z của 5 model fold, trung bình điểm).
Đọc: z (hoặc z+v5) > v5 rõ, ở CẢ CV và val -> thông tin có trong z, head chuyên cho cặp có thể giúp. Không tăng -> z thiếu thông tin, head trên z vô ích.
Chạy:  python -u src/ablation_study/t82_pair_probe.py --save ms_bg --workers 8
Cần: kết quả t76 dump. Kết quả: <RIVA3_OUT>/t82_pair_probe/pairs.csv
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import OUT, WORK, CLASSES                                      # noqa: E402
from t76_gnn_context import aligned, norm_logp, BG                         # noqa: E402

PAIRS = [("NILM", "INFL"), ("INFL", "LSIL"), ("NILM", "LSIL"), ("ASCUS", "NILM"), ("ASCUS", "LSIL"), ("LSIL", "HSIL"), ("HSIL", "SCC"), ("ENDO", "SCC"), ("ENDO", "HSIL"), ("ASCH", "HSIL"), ("ASCH", "SCC")]
GRID = [1e-4, 1e-3, 1e-2, 1e-1]


def fit(X, y, C):
    return LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(X, y)


def prep(Xtr, n):
    s = StandardScaler().fit(Xtr); p = PCA(min(n, Xtr.shape[1], len(Xtr) - 1), random_state=0).fit(s.transform(Xtr))
    return lambda X: p.transform(s.transform(X))


def add(X, v):
    return np.hstack([X, (v[:, None] - v.mean()) / (v.std() + 1e-6)])


def one_pair(an, bn, Ztr, Ytr, Ftr, Str, Zev, Yev, Sev, npca, min_n):
    ai, bi = CLASSES.index(an), CLASSES.index(bn)
    t = np.flatnonzero(np.isin(Ytr, [ai, bi])); v = np.flatnonzero(np.isin(Yev, [ai, bi]))
    yt, yv = Ytr[t] == bi, Yev[v] == bi
    r = dict(pair=f"{an}/{bn}", n_train=len(t), n_val=len(v), n_train_min=int(min(yt.sum(), (~yt).sum())), n_val_min=int(min(yv.sum(), (~yv).sum())))
    if r["n_train_min"] < min_n:
        return r
    Xt = np.asarray(Ztr[t], np.float32); st = Str[t, bi] - Str[t, ai]; folds = Ftr[t]; cv = {}
    pz, pzs = np.zeros(len(t)), np.zeros(len(t))
    preps = {}
    for g in np.unique(folds):
        m = folds != g; f = prep(Xt[m], npca); preps[g] = (f(Xt[m]), f(Xt[~m]))
    for C in GRID:
        o = np.zeros(len(t))
        for g, (A, B) in preps.items():
            m = folds != g
            o[~m] = fit(A, yt[m], C).decision_function(B)
        cv[C] = roc_auc_score(yt, o)
    C = max(cv, key=cv.get)
    for g, (A, B) in preps.items():
        m = folds != g
        pz[~m] = fit(A, yt[m], C).decision_function(B)
        pzs[~m] = fit(add(A, st[m]), yt[m], C).decision_function(np.hstack([B, ((st[~m] - st[m].mean()) / (st[m].std() + 1e-6))[:, None]]))
    r.update(C=C, cv_v5=roc_auc_score(yt, st), cv_z=roc_auc_score(yt, pz), cv_zv5=roc_auc_score(yt, pzs))
    if r["n_val_min"] >= min_n:
        f = prep(Xt, npca); A = f(Xt); sv = Sev[v, bi] - Sev[v, ai]
        m1, m2 = fit(A, yt, C), fit(add(A, st), yt, C)
        d1, d2 = np.zeros(len(v)), np.zeros(len(v))
        for Z in Zev:
            B = f(np.asarray(Z[v], np.float32)); d1 += m1.decision_function(B)
            d2 += m2.decision_function(np.hstack([B, ((sv - st.mean()) / (st.std() + 1e-6))[:, None]]))
        r.update(val_v5=roc_auc_score(yv, sv), val_z=roc_auc_score(yv, d1), val_zv5=roc_auc_score(yv, d2))
    print(f"  xong {r['pair']}: CV v5 {r['cv_v5']:.3f} -> z {r['cv_z']:.3f}, z+v5 {r['cv_zv5']:.3f}" + (f" | val v5 {r['val_v5']:.3f} -> z {r['val_z']:.3f}, z+v5 {r['val_zv5']:.3f}" if "val_v5" in r else " | val: quá ít mẫu"), flush=True)
    return r


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default="ms_bg"); ap.add_argument("--oof", default="MS_bg_oofall"); ap.add_argument("--base", default="MS_bg")
    ap.add_argument("--pca", type=int, default=256); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--min_n", type=int, default=15)
    a = ap.parse_args()
    D = WORK / "t76" / a.save; K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum())
    Kt, Ke = K.iloc[:nt].reset_index(drop=True), K.iloc[nt:].reset_index(drop=True)
    lt = np.flatnonzero(Kt.Y.to_numpy() < BG); keep_v = np.flatnonzero((Ke.split.to_numpy() == "val") & (Ke.Y.to_numpy() < BG))
    Ztr = np.load(D / "z_train.npy", mmap_mode="r")[lt].astype(np.float32); Yt, Ft = Kt.Y.to_numpy()[lt], Kt.fold.to_numpy()[lt]
    St = norm_logp(aligned(a.oof, Kt.iloc[lt].reset_index(drop=True), ["train"]))
    Sv = norm_logp(aligned(a.base, Ke.iloc[keep_v].reset_index(drop=True), ["val"]))
    Zev = [np.load(p, mmap_mode="r")[keep_v].astype(np.float32) for p in sorted(D.glob("z_eval_f*.npy"))]
    print(f"train {len(lt)} tế bào có nhãn | val {len(keep_v)} | z {Ztr.shape[1]} chiều | {len(Zev)} model fold cho val | PCA {a.pca}", flush=True)
    rows = Parallel(n_jobs=a.workers)(delayed(one_pair)(x, y, Ztr, Yt, Ft, St, Zev, Ke.Y.to_numpy()[keep_v], Sv, a.pca, a.min_n) for x, y in PAIRS)
    R = pd.DataFrame(rows)
    for c in ("cv", "val"):
        if f"{c}_v5" in R:
            R[f"{c}_gain_z"] = R[f"{c}_z"] - R[f"{c}_v5"]; R[f"{c}_gain_zv5"] = R[f"{c}_zv5"] - R[f"{c}_v5"]
    d = OUT / "t82_pair_probe"; d.mkdir(parents=True, exist_ok=True); R.to_csv(d / "pairs.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print("\n== AUC theo cặp (head chuyên cho cặp trên z so với v5)"); print(R.round(3).to_string(index=False)); print("->", d, flush=True)
