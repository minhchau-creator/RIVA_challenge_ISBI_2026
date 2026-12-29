"""PX-1 · CÂY CHUYÊN GIA THEO CẶP, CÓ DỰ PHÒNG (CPU). Gốc = v6 (flat_allR). Với mỗi cặp nhầm (a, b):
  - giữ NGUYÊN khối m = p(a) + p(b) của v6 -> các lớp ngoài cặp không đổi; chỉ chia lại trong cặp: p(a) = m(1 − q), p(b) = m q
  - q0 = p6(b) / m (ý kiến v6). Chuyên gia = HGB nhị phân học trên nút train CÓ NHÃN a hoặc b, với bộ đặc trưng RIÊNG cho cặp (ứng viên: base = như v6,
    + F chromatin / viền, + E sừng hoá / chen chúc, + D độ đậm nhân, + K / Kr thuộc tính CONCH)
  - kết hợp CÓ GIỚI HẠN (như R1): logit q = logit q0 + c · tanh((logit q_exp − logit q0) / c)  -> chuyên gia chỉ đẩy tỉ số a:b tối đa e^c lần
  - CHỌN BẰNG CV (fold theo slide của train, KHÔNG dùng val): ứng viên phải tăng AUC cặp trung bình >= --min_gain VÀ dương ở >= (số fold hợp lệ − 1) fold;
    chọn ứng viên tăng nhiều nhất; không ứng viên nào đạt -> GIỮ v6 (dự phòng).
Chuyên gia được áp lần lượt theo thứ tự PAIRS (q0 tính lại trên xác suất hiện tại). Val chỉ để kiểm tra; ghi stage4/pred_MS_bg_t90_px1.csv cho t51.
Chạy:  python -u src/ablation_study/t110_pair_experts.py [--c 2] [--min_gain 0.02] [--write]
"""
import argparse
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import N_FOLDS, CLASSES, ANN_DIR   # noqa: E402
import t90_group_tree as T                     # noqa: E402
from t76_gnn_context import joint_logp, aligned, softmax, fit_pca, apply_pca, root, BG   # noqa: E402
from t74_gnn_dedup import fold_map             # noqa: E402

PAIRS = [("NILM", "INFL"), ("LSIL", "INFL"), ("ASCUS", "LSIL"), ("NILM", "ASCUS"), ("INFL", "ASCUS"), ("LSIL", "HSIL"),
         ("HSIL", "SCC"), ("ENDO", "HSIL"), ("ENDO", "SCC"), ("HSIL", "ASCH")]
BASEF = ["v5", "z", "A", "B", "R"]
CANDS = {"base": BASEF, "F": BASEF + ["F"], "E": BASEF + ["E"], "D": BASEF + ["D"], "K": BASEF + ["K"], "Kr": BASEF + ["Kr"]}


def lo(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def combine(q0, qe, c):
    return 1 / (1 + np.exp(-(lo(q0) + c * np.tanh((lo(qe) - lo(q0)) / c))))


def apply_experts(P, Q, chosen, c):
    """P (N, 9) xác suất chung; Q[(a, b)] = q chuyên gia (N,); chia lại trong cặp theo thứ tự PAIRS."""
    P = P.copy()
    for pr in PAIRS:
        if pr not in chosen:
            continue
        ia, ib = CLASSES.index(pr[0]), CLASSES.index(pr[1]); m = P[:, ia] + P[:, ib]; q0 = P[:, ib] / np.clip(m, 1e-12, None)
        q = combine(q0, Q[pr], c); P[:, ia], P[:, ib] = m * (1 - q), m * q
    return P


def pair_auc(y, q, ia, ib):
    s = (y == ia) | (y == ib)
    return roc_auc_score(y[s] == ib, q[s]) if s.sum() and len(np.unique(y[s])) == 2 and min((y[s] == ia).sum(), (y[s] == ib).sum()) >= 3 else np.nan


def main(a):
    t0 = time.time(); ta = types.SimpleNamespace(engine="hgb", depth=3, iters=300, lr=0.05, leaf=40, cw_pow=0.0, obj="none", save=a.save, base=a.base, suffix="", alpha=1.25)
    D = root(ta); K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum()); Kt = K.iloc[:nt].reset_index(drop=True); Ke = K.iloc[nt:].reset_index(drop=True)
    splits = sorted(Ke.split.unique()); vm = (Ke.split == "val").to_numpy(); Yt, Ye = Kt.Y.to_numpy(), Ke.Y.to_numpy()
    M = np.load(D / "morph.npy").astype(np.float32); A = T.ctx_feats(K, M); pca = D / "t90_pca64.npz"
    if not pca.exists():
        fit_pca(np.load(D / "z_train.npy", mmap_mode="r"), 64, pca)
    Dk = T.dark_feats(K, D / "t90_dark.npy"); X = {"F": T.tex_feats(K, D / "t90_tex.npy"), "E": T.endo_feats(K, D / "t90_endo.npy"), "K": np.load(D / "t96_attr.npy").astype(np.float32)}
    dt = aligned(a.oof, Kt, ["train"]); Bt = joint_logp(dt)
    Pt = T.make_parts(Kt, Bt, apply_pca(np.load(D / "z_train.npy", mmap_mode="r"), pca), M[:nt], A[:nt], False, Dk[:nt], {g: v[:nt] for g, v in X.items()})
    ev = []
    for f in range(N_FOLDS):
        df = aligned(a.base_fold.format(f=f), Ke, splits); Bf = joint_logp(df)
        ev.append((Bf, T.make_parts(Ke, Bf, apply_pca(np.load(D / f"z_eval_f{f}.npy", mmap_mode="r"), pca), M[nt:], A[nt:], False, Dk[nt:], {g: v[nt:] for g, v in X.items()})))
    print(f"[t110] đặc trưng xong ({time.time() - t0:.0f}s) | nút train {nt}, val/test {len(Ke)}", flush=True)
    ann = pd.read_csv(ANN_DIR / "train.csv")[["image_filename", "x", "y", "width", "height", "class"]]; gv = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]
    fold = Kt.fold.to_numpy(); H = {g: np.flatnonzero(fold == g) for g in range(N_FOLDS)}
    cvd = {g: dt.iloc[H[g]].reset_index(drop=True) for g in range(N_FOLDS)}; cvg = {g: ann[ann.image_filename.isin(set(Kt.image_filename[H[g]]))] for g in range(N_FOLDS)}
    # 1. v6 gốc: CV + val / test
    cv6 = {}
    for g in range(N_FOLDS):
        tr = np.flatnonzero(fold != g); hd = T.Head(ta, "flat_allR", {k: v[tr] for k, v in Pt.items()}, Yt[tr]); cv6[g] = hd.joint({k: v[H[g]] for k, v in Pt.items()}, Bt[H[g]])
    hd = T.Head(ta, "flat_allR", Pt, Yt); P6 = np.mean([hd.joint(p, Bf) for Bf, p in ev], 0)
    print(f"[t110] v6 xong ({time.time() - t0:.0f}s)", flush=True)
    # 2. chuyên gia từng cặp × ứng viên: q CV (mọi nút của fold g) + q val/test
    rows, Qcv, Qev = [], {}, {}
    for pa, pb in PAIRS:
        ia, ib = CLASSES.index(pa), CLASSES.index(pb)
        for s, feats in [(k, v) for k, v in CANDS.items() if k in a.cands]:
            Xt = T.assemble(Pt, feats); qcv = {}; gains = []
            for g in range(N_FOLDS):
                tr = np.flatnonzero((fold != g) & ((Yt == ia) | (Yt == ib)))
                ex = T.fit(ta, Xt[tr], (Yt[tr] == ib).astype(int), np.array([0, 1])); qcv[g] = ex(Xt[H[g]])[:, 1]
                P = cv6[g]; q0 = P[:, ib] / np.clip(P[:, ia] + P[:, ib], 1e-12, None); y = Yt[H[g]]
                gains.append(pair_auc(y, combine(q0, qcv[g], a.c), ia, ib) - pair_auc(y, q0, ia, ib))
            tr = np.flatnonzero((Yt == ia) | (Yt == ib)); ex = T.fit(ta, Xt[tr], (Yt[tr] == ib).astype(int), np.array([0, 1]))
            qev = np.mean([ex(T.assemble(p, feats))[:, 1] for _, p in ev], 0); q0v = P6[:, ib] / np.clip(P6[:, ia] + P6[:, ib], 1e-12, None)
            gv_ = pair_auc(Ye[vm], combine(q0v, qev, a.c)[vm], ia, ib) - pair_auc(Ye[vm], q0v[vm], ia, ib)
            gs = np.array(gains); ok = ~np.isnan(gs); Qcv[(pa, pb, s)], Qev[(pa, pb, s)] = qcv, qev
            rows.append(dict(cap=f"{pb}/{pa}", ung_vien=s, cv_gain=np.nanmean(gs) if ok.any() else np.nan, fold_duong=f"{int((gs[ok] > 0).sum())}/{int(ok.sum())}",
                             n_ok=int(ok.sum()), n_pos=int((gs[ok] > 0).sum()), val_gain=gv_))
        print(f"[t110] cặp {pb}/{pa} xong ({time.time() - t0:.0f}s)", flush=True)
    R = pd.DataFrame(rows)
    print("\n== AUC cặp: thay đổi so với v6 khi thêm chuyên gia (giới hạn c = " + f"{a.c:g}) | CV trung bình (số fold dương) || val (chỉ tham khảo)", flush=True)
    Tcv = R.pivot(index="cap", columns="ung_vien", values="cv_gain"); Tf = R.pivot(index="cap", columns="ung_vien", values="fold_duong"); Tv = R.pivot(index="cap", columns="ung_vien", values="val_gain")
    order = [f"{pb}/{pa}" for pa, pb in PAIRS]; cols = [k for k in CANDS if k in a.cands]
    print((Tcv.loc[order, cols].round(3).astype(str) + " (" + Tf.loc[order, cols] + ")").to_string(), flush=True)
    print("-- val:\n" + Tv.loc[order, cols].round(3).to_string(), flush=True)
    # 3. chọn theo CV
    chosen = {}
    for pa, pb in PAIRS:
        r = R[(R.cap == f"{pb}/{pa}") & (R.cv_gain >= a.min_gain) & (R.n_ok > 0) & (R.n_pos >= R.n_ok - 1)]
        if len(r):
            chosen[(pa, pb)] = r.sort_values("cv_gain", ascending=False).iloc[0].ung_vien
    print("\nCHỌN (theo CV): " + (", ".join(f"{pb}/{pa} <- {s}" for (pa, pb), s in chosen.items()) or "không cặp nào -> giữ v6"), flush=True)
    # 4. đánh giá mAP nút: CV + val
    cvm, cvb = [], []
    for g in range(N_FOLDS):
        Pg = apply_experts(cv6[g], {pr: Qcv[(pr[0], pr[1], s)][g] for pr, s in chosen.items()}, chosen, a.c)
        cvm.append(fold_map(cvd[g], Pg, cvg[g], ta)); cvb.append(fold_map(cvd[g], cv6[g], cvg[g], ta))
    Pe = apply_experts(P6, {pr: Qev[(pr[0], pr[1], s)] for pr, s in chosen.items()}, chosen, a.c)
    dv = aligned(a.base, Ke[vm], ["val"]); mb, mm = fold_map(dv, P6[vm], gv, ta), fold_map(dv, Pe[vm], gv, ta)
    gains = np.array(cvm) - np.array(cvb)
    print(f"== px1: CV mAP nút {np.mean(cvm):.4f} vs v6 {np.mean(cvb):.4f} ({gains.mean():+.4f}, {int((gains > 0).sum())}/{N_FOLDS} fold dương; hơi lạc quan vì chọn trên CV) | "
          f"val mAP nút {mb:.4f} -> {mm:.4f} ({mm - mb:+.4f})", flush=True)
    R.to_csv(T.RES.parent / f"t110_pair_experts_{a.tag}.csv", index=False, float_format="%.4f")
    if a.write:
        T.write_pred(ta, a.tag, Ke, Pe)
    print(f"-> {T.RES.parent / ('t110_pair_experts_' + a.tag + '.csv')} | {(time.time() - t0) / 60:.1f} phút", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--save", default="ms_bg"); ap.add_argument("--oof", default="MS_bg_oofall"); ap.add_argument("--base", default="MS_bg")
    ap.add_argument("--base_fold", default="MS_bg_f{f}"); ap.add_argument("--c", type=float, default=2.0); ap.add_argument("--min_gain", type=float, default=0.02)
    ap.add_argument("--write", action="store_true"); ap.add_argument("--tag", default="px1", help="tên file pred: stage4/pred_MS_bg_t90_<tag>.csv")
    ap.add_argument("--cands", nargs="+", default=list(CANDS), choices=list(CANDS), help="ứng viên được xét; base = CHỈ đổi cấu trúc cây (đặc trưng y như v6)")
    main(ap.parse_args())
