"""Vì sao SupCon tốt hơn ở v5 (CV +.0020, val +.0079) nhưng THUA sau head LightGBM (CV −.0023)? Chẩn đoán CPU, không train.
So 2 nền: gốc (t76/ms_bgC, OOF MS_bg_oofall, fold MS_bgC_f*) và SupCon (t76/ms_bgSSC, OOF MS_BGSS_oofall, fold MS_BGSSC_f*).
A. ĐỒNG NHẤT GIỮA 5 MODEL FOLD trên CÙNG nút val/test (head học trên z/logit OOF đến từ 5 model khác nhau, áp lên từng model rồi trung bình):
   cos(z_f, z_g) sau PCA chung (cây cần TOẠ ĐỘ giống nhau), CKA tuyến tính (cùng thông tin dù xoay), argmax v5 trùng, |Δp| L1.
   -> CKA cao mà cos thấp = SupCon xoay/kéo không gian z khác nhau theo fold -> cột z/R của head không chuyển được giữa fold.
B. OOF TỪNG FOLD trên nút train có nhãn: acc, NLL, max p TB, ECE -> fold nào lệch hiệu chỉnh (fold 4 train lại 1500 bước trên bio-lab).
C. (trong run_supcon_gap.sh) bỏ dần nhóm đặc trưng head: flat_v5 / flat_vz / flat_vzA / flat_all / flat_allR cho cả 2 nền -> SupCon mất lợi thế ở nhóm nào.
Chạy: python -u src/ablation_study/an_supcon_gap.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage2"))
from config import WORK, OUT, N_FOLDS, CLASSES   # noqa: E402
from t74_gnn_dedup import load_pred   # noqa: E402

NB = {"goc": ("ms_bgC", "MS_bg_oofall", "MS_bgC_f{f}"), "supcon": ("ms_bgSSC", "MS_BGSS_oofall", "MS_BGSSC_f{f}")}
N_SAMPLE = 20000
rng = np.random.default_rng(0)


def probs(d):
    L = d[[f"logit_{c}" for c in range(len(CLASSES))]].to_numpy(np.float64)
    P = np.exp(L - L.max(1, keepdims=True)); return P / P.sum(1, keepdims=True)


def aligned(name, ids, splits):
    return load_pred(name, splits).drop_duplicates("node_id").set_index("node_id").loc[ids].reset_index()


def pca_of(D, Z):
    f = D / "t90_pca64.npz"
    if f.exists():
        pc = np.load(f); return lambda X: (np.asarray(X, np.float32) - pc["mean"]) @ pc["comps"].T
    from sklearn.decomposition import PCA
    p = PCA(64, random_state=0).fit(np.asarray(Z[np.sort(rng.choice(len(Z), min(40000, len(Z)), replace=False))], np.float32)); return p.transform


def cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def ece(P, y, nb=15):
    c, ok = P.max(1), (P.argmax(1) == y); e = 0.0
    for lo in np.linspace(0, 1, nb + 1)[:-1]:
        m = (c > lo) & (c <= lo + 1 / nb)
        e += m.mean() * abs(ok[m].mean() - c[m].mean()) if m.any() else 0
    return e


rowsA, rowsB = [], []
for nb, (save, oof, bf) in NB.items():
    D = WORK / "t76" / save; K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum()); Kt, Ke = K.iloc[:nt].reset_index(drop=True), K.iloc[nt:].reset_index(drop=True)
    Ztr = np.load(D / "z_train.npy", mmap_mode="r"); tf = pca_of(D, Ztr)
    print(f"\n===== {nb}: {save} | nút train {nt}, val/test {len(Ke)} | cỡ fold (ảnh) {Kt.groupby('fold').image_filename.nunique().to_dict()}", flush=True)
    # A. đồng nhất giữa model fold trên cùng nút val/test
    idx = np.sort(rng.choice(len(Ke), min(N_SAMPLE, len(Ke)), replace=False)); ids = Ke.node_id.to_numpy()[idx]; spl = sorted(Ke.split.unique())
    Z = {f: tf(np.load(D / f"z_eval_f{f}.npy", mmap_mode="r")[idx]) for f in range(N_FOLDS)}
    P = {f: probs(aligned(bf.format(f=f), ids, spl)) for f in range(N_FOLDS)}
    for f in range(N_FOLDS):
        for g in range(f + 1, N_FOLDS):
            a, b = Z[f], Z[g]; cos = np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)
            rowsA.append(dict(nen=nb, cap=f"{f}-{g}", cos_z=cos.mean(), cka_z=cka(a, b), lech_z=np.linalg.norm(a - b, axis=1).mean() / np.linalg.norm(a, axis=1).mean(),
                              argmax_trung=(P[f].argmax(1) == P[g].argmax(1)).mean(), L1_p=np.abs(P[f] - P[g]).sum(1).mean()))
    # B. OOF từng fold trên nút train có nhãn
    d = aligned(oof, Kt.node_id.to_numpy(), ["train"]); Pt = probs(d); y = Kt.Y.to_numpy(); lab = y < len(CLASSES); zn = np.linalg.norm(tf(Ztr[np.flatnonzero(lab)]), axis=1)
    for f in range(N_FOLDS):
        m = lab & (Kt.fold.to_numpy() == f); Pm, ym = Pt[m], y[m]
        rowsB.append(dict(nen=nb, fold=f, n_nut=int(m.sum()), acc=(Pm.argmax(1) == ym).mean(), NLL=-np.log(np.clip(Pm[np.arange(len(ym)), ym], 1e-8, 1)).mean(),
                          maxp_TB=Pm.max(1).mean(), ECE=ece(Pm, ym), norm_z=zn[Kt.fold.to_numpy()[lab] == f].mean()))

pd.set_option("display.width", 220)
A = pd.DataFrame(rowsA); B = pd.DataFrame(rowsB)
print("\n== A. ĐỒNG NHẤT GIỮA 5 MODEL FOLD (cùng nút val/test; cos/CKA/argmax cao = nhất quán, lech_z/L1 thấp = nhất quán)")
print(A.round(4).to_string(index=False))
print("\n-- trung bình 10 cặp:\n" + A.groupby("nen").mean(numeric_only=True).round(4).to_string())
print("-- riêng cặp có fold 4 vs không có fold 4:")
A["co_f4"] = A.cap.str.contains("4"); print(A.groupby(["nen", "co_f4"]).mean(numeric_only=True).round(4).to_string())
print("\n== B. OOF TỪNG FOLD (nút train có nhãn)")
print(B.round(4).to_string(index=False))
res = OUT / "an_supcon_gap"; res.mkdir(parents=True, exist_ok=True); A.to_csv(res / "A_fold_consistency.csv", index=False); B.to_csv(res / "B_oof_per_fold.csv", index=False)
print(f"-> {res}", flush=True)
