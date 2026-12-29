"""M5–M7 · CHUYÊN GIA THEO LỚP ĐÍCH, CÓ RÁC, CHỌN BẰNG mAP CV (sửa 2 lỗi của PX-1b: (1) chuyên gia chỉ thấy tế bào có nhãn nên tuỳ tiện ở nút nền;
(2) chọn bằng AUC cặp trên tế bào có nhãn, không phải bằng mAP). CPU. Gốc = v6 (flat_allR).
Với lớp đích b và nhóm lớp hay bị nhầm G(b) (lấy từ ma trận nhầm lẫn T115):
  ENDO <- {HSIL, SCC, LSIL} (M5) · HSIL <- {SCC, LSIL, INFL, ENDO} (M6) · ASCH <- {HSIL, INFL, LSIL} · LSIL <- {INFL, HSIL, SCC} · ASCUS <- {INFL, LSIL, NILM} (M7)
  chuyên gia = HGB nhị phân 'b hay không': dương = nút train nhãn b; âm = nút nhãn trong G(b) [kind=lab] hoặc + NÚT NỀN train (không nhãn, lấy mẫu) [kind=bg]
  đặc trưng: base (= v6) / +E / +F.
  Áp dụng: trong nhóm {b} ∪ G(b) giữ NGUYÊN khối m = Σ p của v6; q0 = p6(b) / m; q = logit q0 + c·tanh((logit e − logit q0)/c); p(b) = m q, các lớp còn lại của nhóm
  chia lại phần m (1 − q) theo tỉ lệ cũ. Lớp ngoài nhóm không đổi.
  CHỌN: mAP nút trên từng fold CV (train, theo slide) tăng trung bình >= --min_gain và dương >= 4/5 fold; không ứng viên nào đạt -> giữ v6. Val chỉ kiểm tra.
Ghi stage4/pred_MS_bg_t90_<--tag>.csv.
Chạy:  python -u src/ablation_study/t119_class_experts.py --write
"""
import argparse
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import N_FOLDS, CLASSES, ANN_DIR, SEED   # noqa: E402
import t90_group_tree as T                           # noqa: E402
from t76_gnn_context import joint_logp, aligned, fit_pca, apply_pca, root, BG   # noqa: E402
from t74_gnn_dedup import fold_map, to_pred_frame    # noqa: E402

TARGETS = {"ENDO": ["HSIL", "SCC", "LSIL"], "HSIL": ["SCC", "LSIL", "INFL", "ENDO"], "ASCH": ["HSIL", "INFL", "LSIL"],
           "LSIL": ["INFL", "HSIL", "SCC"], "ASCUS": ["INFL", "LSIL", "NILM"]}
BASEF = ["v5", "z", "A", "B", "R"]
FEATS = {"base": BASEF, "E": BASEF + ["E"], "F": BASEF + ["F"]}


def lo(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def apply_one(P, b, G, e, c):
    P = P.copy(); ib = CLASSES.index(b); ig = [CLASSES.index(x) for x in G]; grp = [ib] + ig
    m = P[:, grp].sum(1); q0 = P[:, ib] / np.clip(m, 1e-12, None); q = 1 / (1 + np.exp(-(lo(q0) + c * np.tanh((lo(e) - lo(q0)) / c))))
    rest = P[:, ig] / np.clip((1 - q0)[:, None] * m[:, None], 1e-12, None)   # tỉ lệ cũ trong phần còn lại
    P[:, ib] = m * q; P[:, ig] = rest * (m * (1 - q))[:, None]
    return P


def class_ap(d, P, g, a):
    from t92_class_ap import class_ap as cap
    from t51_submit import make_rows
    bb, Pc = to_pred_frame(d, P); r = cap(make_rows(bb, Pc, 8, a.alpha, 100.0, 1.0, 8.0), g)
    return {k: (v if v >= 0 else np.nan) for k, v in r.items()}


def main(a):
    t0 = time.time(); rng = np.random.default_rng(SEED)
    ta = types.SimpleNamespace(engine="hgb", depth=3, iters=300, lr=0.05, leaf=40, cw_pow=0.0, obj="none", save=a.save, base=a.base, suffix="", alpha=1.25)
    D = root(ta); K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum()); Kt = K.iloc[:nt].reset_index(drop=True); Ke = K.iloc[nt:].reset_index(drop=True)
    splits = sorted(Ke.split.unique()); vm = (Ke.split == "val").to_numpy(); Yt = Kt.Y.to_numpy()
    M = np.load(D / "morph.npy").astype(np.float32); A = T.ctx_feats(K, M); pca = D / "t90_pca64.npz"
    if not pca.exists():
        fit_pca(np.load(D / "z_train.npy", mmap_mode="r"), 64, pca)
    X = {"F": T.tex_feats(K, D / "t90_tex.npy"), "E": T.endo_feats(K, D / "t90_endo.npy")}
    dt = aligned(a.oof, Kt, ["train"]); Bt = joint_logp(dt)
    Pt = T.make_parts(Kt, Bt, apply_pca(np.load(D / "z_train.npy", mmap_mode="r"), pca), M[:nt], A[:nt], False, None, {g: v[:nt] for g, v in X.items()})
    ev = []
    for f in range(N_FOLDS):
        df = aligned(a.base_fold.format(f=f), Ke, splits); Bf = joint_logp(df)
        ev.append((Bf, T.make_parts(Ke, Bf, apply_pca(np.load(D / f"z_eval_f{f}.npy", mmap_mode="r"), pca), M[nt:], A[nt:], False, None, {g: v[nt:] for g, v in X.items()})))
    ann = pd.read_csv(ANN_DIR / "train.csv")[["image_filename", "x", "y", "width", "height", "class"]]; gv = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]
    fold = Kt.fold.to_numpy(); H = {g: np.flatnonzero(fold == g) for g in range(N_FOLDS)}
    cvd = {g: dt.iloc[H[g]].reset_index(drop=True) for g in range(N_FOLDS)}; cvg = {g: ann[ann.image_filename.isin(set(Kt.image_filename[H[g]]))] for g in range(N_FOLDS)}
    cv6 = {}
    for g in range(N_FOLDS):
        tr = np.flatnonzero(fold != g); cv6[g] = T.Head(ta, "flat_allR", {k: v[tr] for k, v in Pt.items()}, Yt[tr]).joint({k: v[H[g]] for k, v in Pt.items()}, Bt[H[g]])
    hd = T.Head(ta, "flat_allR", Pt, Yt); P6 = np.mean([hd.joint(p, Bf) for Bf, p in ev], 0)
    m6 = {g: fold_map(cvd[g], cv6[g], cvg[g], ta) for g in range(N_FOLDS)}; dv = aligned(a.base, Ke[vm], ["val"]); mv6 = fold_map(dv, P6[vm], gv, ta)
    ap6 = {g: class_ap(cvd[g], cv6[g], cvg[g], ta) for g in range(N_FOLDS)}; apv6 = class_ap(dv, P6[vm], gv, ta)
    print(f"[t119] v6: CV mAP nút {np.mean(list(m6.values())):.4f} | val {mv6:.4f} ({time.time() - t0:.0f}s)", flush=True)
    rows, E_cv, E_ev = [], {}, {}
    for b, G in [(k, v) for k, v in TARGETS.items() if k in a.targets]:
        ib = CLASSES.index(b); ig = [CLASSES.index(x) for x in G]
        for kind in a.kinds:
            for fs, feats in [(k, v) for k, v in FEATS.items() if k in a.feats]:
                Xt = T.assemble(Pt, feats); ecv = {}; gm, gap = [], []
                for g in range(N_FOLDS):
                    pos = (fold != g) & (Yt == ib); neg = (fold != g) & np.isin(Yt, ig)
                    if kind == "bg":
                        bgi = np.flatnonzero((fold != g) & (Yt >= BG)); nb = min(len(bgi), a.bg_mult * int(pos.sum() + neg.sum()))
                        neg = neg.copy(); neg[rng.choice(bgi, nb, replace=False)] = True
                    tr = np.flatnonzero(pos | neg); ex = T.fit(ta, Xt[tr], (Yt[tr] == ib).astype(int), np.array([0, 1])); ecv[g] = ex(Xt[H[g]])[:, 1]
                    Pg = apply_one(cv6[g], b, G, ecv[g], a.c); gm.append(fold_map(cvd[g], Pg, cvg[g], ta) - m6[g]); gap.append(class_ap(cvd[g], Pg, cvg[g], ta)[b] - ap6[g][b])
                tr = np.flatnonzero(np.isin(Yt, [ib] + ig) if kind == "lab" else (np.isin(Yt, [ib] + ig) | (Yt >= BG)))
                if kind == "bg":
                    bgi = np.flatnonzero(Yt >= BG); lab_ = np.flatnonzero(np.isin(Yt, [ib] + ig)); tr = np.concatenate([lab_, rng.choice(bgi, min(len(bgi), a.bg_mult * len(lab_)), replace=False)])
                ex = T.fit(ta, Xt[tr], (Yt[tr] == ib).astype(int), np.array([0, 1])); eev = np.mean([ex(T.assemble(p, feats))[:, 1] for _, p in ev], 0)
                Pv = apply_one(P6, b, G, eev, a.c); vg = fold_map(dv, Pv[vm], gv, ta) - mv6; vap = class_ap(dv, Pv[vm], gv, ta)[b] - apv6[b]
                E_cv[(b, kind, fs)], E_ev[(b, kind, fs)] = ecv, eev; gm = np.array(gm)
                rows.append(dict(lop=b, kieu=kind, dac_trung=fs, cv_dmap=gm.mean(), fold_duong=int((gm > 0).sum()), cv_dAP_lop=np.nanmean(gap), val_dmap=vg, val_dAP_lop=vap))
                r = rows[-1]; print(f"   {b:5s} {kind:3s} {fs:4s}: CV ΔmAP {r['cv_dmap']:+.4f} ({r['fold_duong']}/5) ΔAP_{b} {r['cv_dAP_lop']:+.4f} | val ΔmAP {vg:+.4f} ΔAP_{b} {vap:+.4f} ({time.time() - t0:.0f}s)", flush=True)
    R = pd.DataFrame(rows); chosen = {}
    for b in a.targets:
        r = R[(R.lop == b) & (R.cv_dmap >= a.min_gain) & (R.fold_duong >= 4)]
        if len(r):
            chosen[b] = tuple(r.sort_values("cv_dmap", ascending=False).iloc[0][["kieu", "dac_trung"]])
    print("\nCHỌN (theo mAP CV): " + (", ".join(f"{b} <- {k}/{f}" for b, (k, f) in chosen.items()) or "không lớp nào -> giữ v6"), flush=True)
    Pe, cvm = P6.copy(), []
    for g in range(N_FOLDS):
        Pg = cv6[g]
        for b, (k, f) in chosen.items():
            Pg = apply_one(Pg, b, TARGETS[b], E_cv[(b, k, f)][g], a.c)
        cvm.append(fold_map(cvd[g], Pg, cvg[g], ta) - m6[g])
    for b, (k, f) in chosen.items():
        Pe = apply_one(Pe, b, TARGETS[b], E_ev[(b, k, f)], a.c)
    mv = fold_map(dv, Pe[vm], gv, ta); cvm = np.array(cvm)
    print(f"== {a.tag}: CV ΔmAP {cvm.mean():+.4f} ({int((cvm > 0).sum())}/5 fold dương; hơi lạc quan vì chọn trên CV) | val mAP nút {mv6:.4f} -> {mv:.4f} ({mv - mv6:+.4f})", flush=True)
    R.to_csv(T.RES.parent / f"t119_{a.tag}.csv", index=False, float_format="%.4f")
    if a.write and chosen:
        T.write_pred(ta, a.tag, Ke, Pe)
    print(f"-> {(time.time() - t0) / 60:.1f} phút", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--save", default="ms_bg"); ap.add_argument("--oof", default="MS_bg_oofall"); ap.add_argument("--base", default="MS_bg")
    ap.add_argument("--base_fold", default="MS_bg_f{f}"); ap.add_argument("--c", type=float, default=2.0); ap.add_argument("--min_gain", type=float, default=0.001)
    ap.add_argument("--bg_mult", type=int, default=2, help="kind=bg: số nút nền lấy mẫu = bg_mult × số nút có nhãn của nhóm"); ap.add_argument("--tag", default="px2")
    ap.add_argument("--write", action="store_true"); ap.add_argument("--targets", nargs="+", default=list(TARGETS), choices=list(TARGETS))
    ap.add_argument("--kinds", nargs="+", default=["lab", "bg"], choices=["lab", "bg"]); ap.add_argument("--feats", nargs="+", default=list(FEATS), choices=list(FEATS))
    main(ap.parse_args())
