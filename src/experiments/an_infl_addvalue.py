"""PHÂN TÍCH · đặc trưng nhân MỚI có THÊM thông tin ngoài v5 (UNI2-h + LoRA) và các đặc trưng hình thái v6 đã có không? (CPU ~5 phút)
Cần: <RIVA3_OUT>/an_infl/cell_features.csv (an_infl_features.py) + <RIVA3_WORK>/stage4/pred_MS_bg_oofall.csv (v5 OOF trên nút train, từ server).
Ghép mỗi tế bào GT train với nút v5 OOF cùng nhãn gần nhất (<= 15 px). Với từng cặp INFL vs X, AUC (CV 5 phần THEO SLIDE) của:
  (a) MỐC = log p(c | tế bào) 8 lớp + logit p_tb của v5  +  hình thái v6 ĐÃ CÓ (log diện tích, diện tích so với ảnh, độ tròn, độ đặc, độ lệch tâm)
  (b) MỐC + đặc trưng MỚI (độ xám / H so với ảnh, vành quanh nhân, số nhân cùng cỡ sát bên, độ sắc viền, kết cấu, độ gồ ghề, trục dài / ngắn ...)
  bằng 2 mô hình: logistic và HGB (giống head cây v6). Δ = (b) − (a) > ~.01 ổn định -> đáng đưa vào head v6 thành nhóm đặc trưng mới.
Chạy:  python -u src/experiments/an_infl_addvalue.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, CLASSES, slide_of   # noqa: E402

PAIRS = ("LSIL", "ASCUS", "ASCH", "HSIL", "NILM")
OLD = ["log_area", "rel_log_area", "circ", "solidity", "ecc"]
NEW = ["rel_g", "rel_h", "halo_g", "halo_h", "n_same", "edge", "glcm_contrast", "glcm_homog", "rough", "major", "minor", "h_mean", "h_std", "h_fine", "entropy"]


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    F = pd.read_csv(OUT / "an_infl" / "cell_features.csv"); F = F[F.split == "train"].reset_index(drop=True)
    P = pd.read_csv(WORK / "stage4" / "pred_MS_bg_oofall.csv"); P = P[P.y_label >= 0].reset_index(drop=True)
    L = P[[f"logit_{c}" for c in range(9)]].to_numpy(np.float64); L = L - L.max(1, keepdims=True); Pr = np.exp(L) / np.exp(L).sum(1, keepdims=True)
    ptb = np.clip(Pr[:, :8].sum(1), 1e-6, 1 - 1e-6); V = np.c_[np.log(np.clip(Pr[:, :8] / ptb[:, None], 1e-9, 1)), np.log(ptb / (1 - ptb))]
    vcols = [f"v5_lp_{c}" for c in CLASSES] + ["v5_logit_ptb"]; idx = np.full(len(F), -1)
    by = {f: g for f, g in P.groupby("image_filename")}
    for f, ii in F.groupby("image_filename").indices.items():
        g = by.get(f)
        if g is None:
            continue
        d, j = cKDTree(g[["x", "y"]].to_numpy(float)).query(F.loc[ii, ["gx", "gy"]].to_numpy(float))
        lab_ok = g.y_label.to_numpy()[j] == F.cls.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()[ii]
        idx[ii[(d <= 15) & lab_ok]] = g.index.to_numpy()[j[(d <= 15) & lab_ok]]
    ok = idx >= 0; F = F[ok].reset_index(drop=True); F[vcols] = V[idx[ok]]
    print(f"[add] {ok.sum()} / {len(ok)} tế bào train ghép được với nút v5 OOF", flush=True)
    grp = F.image_filename.map(slide_of).to_numpy(); rows = []
    mk = {"logistic": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced")),
          "HGB": lambda: HGB(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=0)}
    for o in PAIRS:
        m = F.cls.isin(["INFL", o]).to_numpy(); y = (F.cls[m] == o).astype(int).to_numpy(); g = grp[m]
        r = dict(cap=f"INFL vs {o}", n=int(m.sum()), n_khac=int(y.sum()))
        for name, cols in (("v5", vcols), ("moc", vcols + OLD), ("moc+moi", vcols + OLD + NEW), ("chi_hinh_thai", OLD + NEW)):
            X = F.loc[m, cols].to_numpy(np.float64)
            for mn, f_ in mk.items():
                pr = np.zeros(len(y))
                for tr, te in GroupKFold(5).split(X, y, g):
                    pr[te] = f_().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                r[f"{mn}_{name}"] = roc_auc_score(y, pr)
        r["Δ_logistic"] = r["logistic_moc+moi"] - r["logistic_moc"]; r["Δ_HGB"] = r["HGB_moc+moi"] - r["HGB_moc"]; rows.append(r)
        print(f"[add] {r['cap']}: HGB mốc {r['HGB_moc']:.3f} -> +mới {r['HGB_moc+moi']:.3f} (Δ {r['Δ_HGB']:+.3f}) | logistic Δ {r['Δ_logistic']:+.3f}", flush=True)
    R = pd.DataFrame(rows); od = OUT / "an_infl"; R.to_csv(od / "addvalue.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print("\n== AUC (CV theo slide). v5 = chỉ xác suất v5; mốc = v5 + hình thái v6 đã có; +mới = thêm đặc trưng nhân mới; chi_hinh_thai = KHÔNG dùng v5\n"
          + R[["cap", "n_khac", "HGB_v5", "HGB_moc", "HGB_moc+moi", "Δ_HGB", "logistic_moc", "logistic_moc+moi", "Δ_logistic", "HGB_chi_hinh_thai"]].round(3).to_string(index=False), flush=True)
    print(f"-> {od / 'addvalue.csv'}\n=== DONE", flush=True)


if __name__ == "__main__":
    main()
