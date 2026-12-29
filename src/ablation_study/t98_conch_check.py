"""CHẨN ĐOÁN vì sao CONCH (t96) tăng CV / val nhưng giảm final, để chọn cách dùng CONCH khác. Chỉ CPU, vài phút. Không dùng điểm final.
(1) LỆCH PHÂN BỐ: mỗi thuộc tính, độ lệch chuẩn hoá (SMD) của trung bình trên ảnh test FINAL so với train; so cùng thước đo với z UNI2-h (PCA 10)
    và với bản chuẩn hoá theo ảnh (Kr). SMD lớn ở K nhưng nhỏ ở Kr -> lệch theo ẢNH -> Kr bền hơn.
(2) THÔNG TIN MỚI: R² đoán từng thuộc tính từ z UNI2-h (probe_uni.csv của t96) cho các thuộc tính đã kiểm chứng.
(3) LỚP HIẾM: AUC TRONG CÙNG ẢNH của các thuộc tính đã kiểm chứng cho các cặp đang lỗi (ASCH/INFL, ASCH/HSIL, ASCUS/INFL, ENDO/HSIL, HSIL/SCC...).
Chạy:  python -u src/ablation_study/t98_conch_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import WORK, OUT, CLASSES, images_of   # noqa: E402
from t96_conch_attr import ATTR                     # noqa: E402

D = WORK / "t76" / "ms_bg"; BG = len(CLASSES)
GOOD = ["nc_high", "cyto_scant", "cell_flat_large", "cell_small_round", "cyto_abundant", "nc_low"]   # trục cỡ / N:C mà CONCH bắt được (cổng t96)
PAIRS = [("ASCH", "INFL"), ("ASCH", "HSIL"), ("ASCUS", "INFL"), ("ASCUS", "LSIL"), ("ENDO", "HSIL"), ("ENDO", "SCC"), ("HSIL", "SCC"), ("LSIL", "INFL"), ("HSIL", "NILM")]


def smd(X, a, b):
    s = X[a].std(0) + 1e-6
    return np.abs(X[b].mean(0) - X[a].mean(0)) / s


if __name__ == "__main__":
    K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum()); A = np.load(D / "t96_attr.npy").astype(np.float32)
    cols = [f"{n}@{px}" for px in (224, 448) for n in ATTR]; fin = set(images_of("final"))
    grp = np.where(K.split == "train", "train", np.where(K.split == "val", "val", np.where(K.image_filename.isin(fin), "final", "prelim")))
    print("số nút:", pd.Series(grp).value_counts().to_dict(), flush=True)
    Ar = A.copy()                                                                          # Kr (trọng số đều, đủ cho chẩn đoán)
    for _, idx in K.groupby("image_filename", sort=False).indices.items():
        Ar[idx] -= A[idx].mean(0)
    pc = np.load(D / "t90_pca64.npz"); W, mu = pc["comps"][:10], pc["mean"]
    Zt = (np.asarray(np.load(D / "z_train.npy", mmap_mode="r"), dtype=np.float32) - mu) @ W.T
    Ze = (np.asarray(np.load(D / "z_eval_f0.npy", mmap_mode="r"), dtype=np.float32) - mu) @ W.T; Z = np.concatenate([Zt, Ze])
    tr, va, fi = grp == "train", grp == "val", grp == "final"
    print("\n(1) LỆCH PHÂN BỐ — SMD trung bình |test FINAL − train| / độ lệch chuẩn train (val để đối chiếu):")
    rows = [dict(nhom="z UNI2-h (PCA 10)", val=smd(Z, tr, va).mean(), final=smd(Z, tr, fi).mean()),
            dict(nhom="K: 78 thuộc tính CONCH", val=smd(A, tr, va).mean(), final=smd(A, tr, fi).mean()),
            dict(nhom="Kr: K trừ mặt bằng ảnh", val=smd(Ar, tr, va).mean(), final=smd(Ar, tr, fi).mean())]
    gi = [cols.index(f"{g}@{px}") for g in GOOD for px in (224, 448)]
    rows += [dict(nhom="K gọn (trục N:C, 12 cột)", val=smd(A[:, gi], tr, va).mean(), final=smd(A[:, gi], tr, fi).mean()),
             dict(nhom="Kr gọn (12 cột)", val=smd(Ar[:, gi], tr, va).mean(), final=smd(Ar[:, gi], tr, fi).mean())]
    pd.set_option("display.width", 200); print(pd.DataFrame(rows).round(3).to_string(index=False))
    s = pd.Series(smd(A, tr, fi), index=cols).sort_values(ascending=False); print("\n8 thuộc tính lệch nhiều nhất trên FINAL:\n" + s.head(8).round(2).to_string())
    p = OUT / "t96_conch_attr" / "probe_uni.csv"
    if p.exists():
        R = pd.read_csv(p, index_col=0).iloc[:, 0]
        print("\n(2) R² đoán thuộc tính đã kiểm chứng từ z UNI2-h (thấp = thông tin MỚI):\n" + R.reindex([f"{g}@{px}" for g in GOOD for px in (224, 448)]).round(2).to_string())
    Y = K.Y.to_numpy(); lab = (Y < BG) & (grp != "final") & (grp != "prelim"); out = []
    for a, b in PAIRS:
        ia, ib = CLASSES.index(a), CLASSES.index(b); m = lab & np.isin(Y, [ia, ib])
        for g in GOOD:
            for px in (224, 448):
                j = cols.index(f"{g}@{px}"); v, w = [], []
                for _, idx in K[m].groupby("image_filename").indices.items():
                    ii = np.flatnonzero(m)[idx]; ya = Y[ii] == ia
                    if ya.sum() >= 2 and (~ya).sum() >= 2:
                        v.append(roc_auc_score(ya, A[ii, j])); w.append(ya.sum() * (~ya).sum())
                out.append(dict(cap=f"{a} > {b}", thuoc_tinh=f"{g}@{px}", auc_gop=roc_auc_score(Y[m] == ia, A[m, j]), auc_trong_anh=np.average(v, weights=w) if v else np.nan, so_anh=len(v)))
    O = pd.DataFrame(out); O["xa_05"] = (O.auc_trong_anh - .5).abs()
    best = O.sort_values("xa_05", ascending=False).groupby("cap").head(2)
    print("\n(3) Thuộc tính trục N:C tách cặp lỗi TRONG CÙNG ẢNH (2 thuộc tính mạnh nhất mỗi cặp; > .5 = lớp đầu cao hơn, < .5 = thấp hơn):\n"
          + best.sort_values("cap")[["cap", "thuoc_tinh", "auc_gop", "auc_trong_anh", "so_anh"]].round(3).to_string(index=False))
    print("-> xong", flush=True)
