"""T133 ĐƯA 5 MODEL FOLD v5 VỀ CÙNG THANG TỰ TIN trước head v6 (temperature scaling theo fold).
Lý do (an_supcon_gap 2026-12-02): SupCon các fold dừng ở bước rất khác nhau -> maxp OOF theo fold .65/.61/.57/.53/.68, argmax trùng giữa fold .54 (gốc .60);
head chỉ dùng logit v5 (flat_v5) tụt −.019 CV với SupCon (gốc −.005) -> head học trên OOF trộn 5 thang tự tin rồi đọc sai ở fold khác.
Cách: mỗi model fold f có T_f (logit lớp) và Tp_f (logit p_tb):
  ent : KHÔNG NHÃN — cả 5 model dự đoán CÙNG nút val/test -> chọn T_f để entropy TB của mọi model = trung vị 5 model (không rò rỉ).
  nllg: MỘT T, Tp chung fit NLL trên toàn bộ OOF train (không theo fold).
  nll : T_f tối thiểu NLL trên nút OOF CÓ NHÃN của fold f (rò rỉ nhẹ 1 tham số / fold vào CV) — chỉ để tham khảo.
Áp T_f cho: OOF train của ảnh fold f (pred_<oof>) và pred val/test của model f (pred_<base>_f{f}); pred_<base> = trung bình xác suất 5 fold đã hiệu chỉnh.
Ghi: stage4/pred_<oof>_<tag>.csv, pred_<base>_<tag>.csv, pred_<base>_<tag>_f{f}.csv  (tag = T<mode>). Sau đó t90 --oof <oof>_<tag> --base <base>_<tag> --base_fold <base>_<tag>_f{f}.
"""
# THƯ VIỆN (hiệu chỉnh độ tự tin giữa các fold, thí nghiệm)
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, N_FOLDS, CLASSES   # noqa: E402

NC = len(CLASSES); LC = [f"logit_{c}" for c in range(NC)]


# Softmax.
def sm(L):
    e = np.exp(L - L.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


# Độ phân vân trung bình.
def ent(L, T):
    P = sm(L / T); return float(-(P * np.log(np.clip(P, 1e-12, 1))).sum(1).mean())


# Độ phân vân với bài toán 2 lớp.
def bent(z, T):
    p = np.clip(1 / (1 + np.exp(-z / T)), 1e-9, 1 - 1e-9); return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)).mean())


# Tìm nhiệt độ cho đạt mức phân vân mong muốn.
def solve(fn, target, lo=0.2, hi=5.0):
    """fn(T) tăng theo T -> tìm T để fn(T) = target (chia đôi trên log T)."""
    a, b = np.log(lo), np.log(hi)
    for _ in range(50):
        m = (a + b) / 2; a, b = (m, b) if fn(np.exp(m)) < target else (a, m)
    return float(np.exp((a + b) / 2))


# Nhiệt độ cho loss nhỏ nhất.
def nll_T(L, y):
    best = min(np.exp(np.linspace(np.log(0.2), np.log(5), 121)), key=lambda T: -np.log(np.clip(sm(L / T)[np.arange(len(y)), y], 1e-12, 1)).mean())
    return float(best)


# Như trên, cho 2 lớp.
def bnll_T(z, y):
    def f(T):
        p = np.clip(1 / (1 + np.exp(-z / T)), 1e-9, 1 - 1e-9); return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    return float(min(np.exp(np.linspace(np.log(0.2), np.log(5), 121)), key=f))


# Đổi xác suất sang logit.
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


# Chương trình chính.
def main(a):
    st = WORK / "stage4"; K = pd.read_csv(WORK / "t76" / a.save / "keepers.csv"); tag = f"T{a.mode}" + ("p1" if a.tp1 else "")
    Kt = K[K.split == "train"]; Ke = K[K.split != "train"]; fold_img = Kt.drop_duplicates("image_filename").set_index("image_filename").fold
    F = {f: pd.read_csv(st / f"pred_{a.base}_f{f}.csv") for f in range(N_FOLDS)}; O = pd.read_csv(st / f"pred_{a.oof}.csv")
    T, Tp = {}, {}
    if a.mode == "ent":
        ev = {f: F[f].drop_duplicates("node_id").set_index("node_id").loc[Ke.node_id.to_numpy()] for f in range(N_FOLDS)}
        H = {f: ent(ev[f][LC].to_numpy(np.float64), 1.0) for f in range(N_FOLDS)}; Hp = {f: bent(logit(ev[f].plab.to_numpy()), 1.0) for f in range(N_FOLDS)}
        h0, hp0 = np.median(list(H.values())), np.median(list(Hp.values()))
        for f in range(N_FOLDS):
            L = ev[f][LC].to_numpy(np.float64); z = logit(ev[f].plab.to_numpy())
            T[f] = solve(lambda t: ent(L, t), h0); Tp[f] = solve(lambda t: bent(z, t), hp0)
            print(f"fold {f}: entropy lớp {H[f]:.4f} -> đích {h0:.4f}: T {T[f]:.3f} | entropy p_tb {Hp[f]:.4f} -> {hp0:.4f}: Tp {Tp[f]:.3f}", flush=True)
    elif a.mode == "nllg":                                                     # MỘT T, Tp chung cho mọi fold, fit trên toàn bộ OOF train (2 tham số toàn cục, như chọn γ)
        lab = Kt[Kt.Y < NC]; d = O.drop_duplicates("node_id").set_index("node_id")
        t = nll_T(d.loc[lab.node_id.to_numpy(), LC].to_numpy(np.float64), lab.Y.to_numpy())
        tp = bnll_T(logit(d.loc[Kt.node_id.to_numpy()].plab.to_numpy()), (Kt.Y.to_numpy() < NC).astype(float))
        T = {f: t for f in range(N_FOLDS)}; Tp = {f: tp for f in range(N_FOLDS)}; print(f"T chung {t:.3f} | Tp chung {tp:.3f}", flush=True)
    else:
        lab = Kt[Kt.Y < NC]; d = O.drop_duplicates("node_id").set_index("node_id")
        for f in range(N_FOLDS):
            r = lab[lab.fold == f]; L = d.loc[r.node_id.to_numpy(), LC].to_numpy(np.float64); T[f] = nll_T(L, r.Y.to_numpy())
            rr = Kt[Kt.fold == f]; z = logit(d.loc[rr.node_id.to_numpy()].plab.to_numpy()); Tp[f] = bnll_T(z, (rr.Y.to_numpy() < NC).astype(float))
            print(f"fold {f}: T {T[f]:.3f} (NLL trên {len(r)} nút có nhãn) | Tp {Tp[f]:.3f}", flush=True)

    if a.tp1:                                                                  # chỉ T cho logit lớp, giữ nguyên p_tb (không đụng cân bằng det / p_tb — thứ CV/val không đo được)
        Tp = {f: 1.0 for f in range(N_FOLDS)}; print("--tp1: Tp = 1 (p_tb giữ nguyên)", flush=True)

    def apply(df, t, tp):
        df = df.copy(); df[LC] = df[LC].to_numpy(np.float64) / t; df["plab"] = 1 / (1 + np.exp(-logit(df.plab.to_numpy()) / tp)); return df
    for f in range(N_FOLDS):
        F[f] = apply(F[f], T[f], Tp[f]); F[f].to_csv(st / f"pred_{a.base}_{tag}_f{f}.csv", index=False, float_format="%.5f")
    fo = O.image_filename.map(fold_img).fillna(-1).astype(int).to_numpy(); O2 = O.copy()
    for f in range(N_FOLDS):
        m = fo == f
        if m.any():
            O2.loc[m] = apply(O.loc[m], T[f], Tp[f])
    print(f"OOF: {int((fo >= 0).sum())}/{len(O)} dòng có fold (dòng không fold giữ nguyên)", flush=True)
    O2.to_csv(st / f"pred_{a.oof}_{tag}.csv", index=False, float_format="%.5f")
    B = pd.read_csv(st / f"pred_{a.base}.csv"); ids = B.node_id.to_numpy()
    P = np.mean([sm(F[f].drop_duplicates("node_id").set_index("node_id").loc[ids, LC].to_numpy(np.float64)) for f in range(N_FOLDS)], 0)
    pl = np.mean([F[f].drop_duplicates("node_id").set_index("node_id").loc[ids].plab.to_numpy() for f in range(N_FOLDS)], 0)
    B[LC] = np.log(np.clip(P, 1e-8, 1)); B["plab"] = pl; B.to_csv(st / f"pred_{a.base}_{tag}.csv", index=False, float_format="%.5f")
    print(f"-> pred_{a.oof}_{tag}, pred_{a.base}_{tag}, pred_{a.base}_{tag}_f0..4", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", required=True); ap.add_argument("--base", required=True); ap.add_argument("--oof", required=True)
    ap.add_argument("--mode", choices=["ent", "nll", "nllg"], default="ent")
    ap.add_argument("--tp1", action="store_true", help="giữ Tp = 1 (chỉ hiệu chỉnh logit lớp); tag thêm 'p1'")
    main(ap.parse_args())
