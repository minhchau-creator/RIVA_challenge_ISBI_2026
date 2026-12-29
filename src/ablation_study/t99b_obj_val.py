"""v7 #18a / #18b · head "ĐƯỢC GÁN NHÃN" học trên VAL (detector out-of-sample, giống test), thay vì train (detector in-sample -> #18 thất bại).
Head lớp giữ NGUYÊN v6 (flat_allR, học trên train). Chỉ thừa số p_tb trong conf = det^1.25 · p(c) · p_tb^γ được thay / trộn.
Đánh giá: CV 5 phần THEO SLIDE ngay trên val (head học trên 4 phần slide, chấm phần còn lại) -> mAP chỉ trên nút cho toàn val (ghép OOF) và từng phần.
Bản nộp: head học trên TOÀN BỘ val, áp cho test. Đặc trưng = trung bình 5 model v5 fold (như cách v6 chấm val / test).
Biến thể: det_full / det_mix (có đặc trưng điểm det) · nodet_full / nodet_mix (#18b, bỏ điểm det và thứ hạng det). Ràng buộc đơn điệu +1 với logit det, logit p_tb v5.
Chạy:  python -u src/ablation_study/t99b_obj_val.py [--write]   -> stage4/pred_MS_bg_t90_obj_<biến thể>_val.csv cho t51
"""
import argparse
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import WORK, N_FOLDS, SEED, ANN_DIR, slide_of   # noqa: E402
import t90_group_tree as T                                     # noqa: E402
from t76_gnn_context import joint_logp, aligned, softmax, fit_pca, apply_pca, root, BG   # noqa: E402
from t74_gnn_dedup import fold_map                              # noqa: E402

VARIANTS = {"det_full": (True, 1.0), "det_mix": (True, 0.5), "nodet_full": (False, 1.0), "nodet_mix": (False, 0.5),
            "nodet_fullP": (False, 1.0), "nodet_mixP": (False, 0.5)}         # ...P: thêm nhóm P thói quen gán nhãn (T103: đứng riêng + ngân sách theo ảnh)


def obj_X(p, use_det, use_P=False):
    O = p["O"] if use_det else p["O"][:, [1, 3, 4, 5]]                         # bỏ cột 0 (logit det) và 2 (thứ hạng det)
    X = np.concatenate([O, p["pc"], p["A"], p["B"], p["R"]] + ([p["P"]] if use_P else []), 1); mono = np.zeros(X.shape[1], int)
    mono[[0, 1] if use_det else [0]] = 1                                         # logit det, logit p_tb v5 (hoặc chỉ logit p_tb)
    return X, mono.tolist()


def fit_obj(X, y, mono, leaf):
    return HGB(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=leaf, monotonic_cst=mono, early_stopping=False, random_state=SEED).fit(X, y)


def lo(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--leaf", type=int, default=100); ap.add_argument("--write", action="store_true"); ap.add_argument("--save", default="ms_bg")
    ap.add_argument("--oof", default="MS_bg_oofall"); ap.add_argument("--base", default="MS_bg"); ap.add_argument("--base_fold", default="MS_bg_f{f}"); ap.add_argument("--alpha", type=float, default=1.25)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    a = ap.parse_args(); ta = types.SimpleNamespace(engine="hgb", depth=3, iters=300, lr=0.05, leaf=40, cw_pow=0.0, obj="none", save=a.save, base=a.base, suffix="_val")
    D = root(a); K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum()); Kt = K.iloc[:nt].reset_index(drop=True); Ke = K.iloc[nt:].reset_index(drop=True)
    splits = sorted(Ke.split.unique()); vm = (Ke.split == "val").to_numpy(); M = np.load(D / "morph.npy").astype(np.float32); A = T.ctx_feats(K, M); pca = D / "t90_pca64.npz"
    if not pca.exists():
        fit_pca(np.load(D / "z_train.npy", mmap_mode="r"), 64, pca)
    # 1. head lớp v6 (học trên train, như t90 flat_allR)
    dt = aligned(a.oof, Kt, ["train"]); Pt = T.make_parts(Kt, joint_logp(dt), apply_pca(np.load(D / "z_train.npy", mmap_mode="r"), pca), M[:nt], A[:nt], False)
    hd = T.Head(ta, "flat_allR", Pt, Kt.Y.to_numpy()); Pe, parts = [], []
    for f in range(N_FOLDS):
        df = aligned(a.base_fold.format(f=f), Ke, splits); Bf = joint_logp(df)
        p = T.make_parts(Ke, Bf, apply_pca(np.load(D / f"z_eval_f{f}.npy", mmap_mode="r"), pca), M[nt:], A[nt:], False, None, {"det": df.det_score.to_numpy()})
        Pe.append(hd.joint(p, Bf)); parts.append(p)
    Pe = np.mean(Pe, 0); Pc = Pe[:, :BG] / Pe[:, :BG].sum(1, keepdims=True); cell0 = Pe[:, :BG].sum(1)       # v6: p(c | tb) và p_tb (= v5)
    P = {k: np.mean([p[k] for p in parts], 0) for k in ("O", "pc", "A", "B", "R")}                          # đặc trưng trung bình 5 model fold
    if any(v.endswith("P") for v in a.variants):
        P["P"] = T.policy_feats(K, D / "t90_policy.npy")[nt:]; print(f"nhóm P: có nhân {np.mean(np.isfinite(P['P'][:, 0])):.1%} nút", flush=True)
    print(f"nút val {vm.sum()} (có nhãn {np.mean(Ke.Y.to_numpy()[vm] < BG):.1%}), test {int((~vm).sum())} | head lớp v6 xong", flush=True)
    # 2. head "được gán nhãn" trên VAL, CV theo slide
    iv = np.flatnonzero(vm); y = (Ke.Y.to_numpy()[iv] < BG).astype(int); grp = Ke.image_filename.iloc[iv].map(slide_of).to_numpy()
    folds = list(GroupKFold(5).split(iv, groups=grp)); gv = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]
    dv = aligned(a.base, Ke[vm], ["val"]); J0 = Pe[vm]
    def score(J, idx_local):
        ims = set(Ke.image_filename.iloc[iv[idx_local]])
        return fold_map(dv.iloc[idx_local].reset_index(drop=True), J[idx_local], gv[gv.image_filename.isin(ims)], a)
    base_all = fold_map(dv, J0, gv, a); base_f = [score(J0, te) for _, te in folds]
    print(f"v6 (p_tb của v5): val mAP nút {base_all:.4f} | theo 5 phần slide: " + " ".join(f"{x:.4f}" for x in base_f), flush=True)
    for name in a.variants:
        use_det, w = VARIANTS[name]; X, mono = obj_X(P, use_det, name.endswith("P")); q = np.zeros(len(iv))
        for tr, te in folds:
            q[te] = fit_obj(X[iv][tr], y[tr], mono, a.leaf).predict_proba(X[iv][te])[:, 1]
        cell = 1 / (1 + np.exp(-(w * lo(q) + (1 - w) * lo(cell0[iv])))); J = np.c_[cell[:, None] * Pc[iv], 1 - cell]
        gains = [score(J, te) - b for (_, te), b in zip(folds, base_f)]; m = fold_map(dv, J, gv, a)
        print(f"== {name}: val mAP nút (OOF trên val) {m:.4f} ({m - base_all:+.4f}) | lợi từng phần slide " + " ".join(f"{g:+.4f}" for g in gains)
              + f" ({sum(g > 0 for g in gains)}/5 dương)", flush=True)
        if a.write:                                                             # bản nộp: val dùng q OOF (để t51 chấm đúng), test dùng head học trên TOÀN BỘ val
            full = fit_obj(X[iv], y, mono, a.leaf); qa = full.predict_proba(X)[:, 1]; qa[iv] = q
            ca = 1 / (1 + np.exp(-(w * lo(qa) + (1 - w) * lo(cell0)))); T.write_pred(types.SimpleNamespace(**{**vars(ta), "obj": "on"}), f"obj_{name}", Ke, np.c_[ca[:, None] * Pc, 1 - ca])
    print("-> xong", flush=True)
