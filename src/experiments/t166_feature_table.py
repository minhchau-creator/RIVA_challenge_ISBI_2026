"""T166 — BẢNG +/- ĐIỂM CỦA TỪNG ĐẶC TRƯNG trong head của thầy (không train lại, chỉ dùng checkpoint T162 đã có).

  perm  : PERMUTATION IMPORTANCE trên CV 5 fold theo slide (đúng thước đo 'chỉ lớp' của T162).
          Với mỗi fold: nạp head fold{f}.pt, tính mAP giữ lại; rồi XÁO TRỘN một nhóm cột giữa các nút giữ lại (cùng một hoán vị cho mọi
          bản sao của đặc trưng đó: tuyệt đối, so-trong-ảnh, hạng, đầu vào Confidence) và tính lại.
          đóng góp = mAP gốc − mAP khi xáo  (> 0: head DÙNG đặc trưng đó; ≈ 0: không dùng / thừa).
  probe : đặc trưng có THÔNG TIN không, và có TRÙNG với UNI2-h không? (hồi quy logistic, 5 fold theo slide, nút train có nhãn)
          (1) chỉ nhóm đó            -> macro-F1 8 lớp (thông tin riêng)
          (2) ý kiến v5 + nhóm đó    -> ΔF1 so với chỉ v5 (thông tin THÊM được ngoài UNI2-h LoRA)
          (3) z UNI2-h (PCA 64) -> từng đặc trưng: R² (UNI2-h đã mã hoá đặc trưng đó bao nhiêu)
  Nút train (CV) = detection RT-DETR OOF (không phải Co-DETR) -> kết quả CV KHÔNG phụ thuộc Co-DETR.

  python -u src/experiments/t166_feature_table.py perm  --tags adv_h_mrel_a_vk adv_h_mrel_r_vk
  python -u src/experiments/t166_feature_table.py probe
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_S = Path(__file__).resolve().parents[1]
for _p in (_S, _S / "stage2", _S / "stage3", _S / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from config import N_FOLDS, ANN_DIR, CLASSES, OUT   # noqa: E402

NC_NAMES = ["diện tích", "lệch tâm mask", "ổn định khi dời click", "xác suất tại click", "xác suất TB trong mask", "độ dẹt (ecc)",
            "độ đặc (solidity)", "độ tròn", "độ đậm OD", "độ lệch chuẩn xám", "Dice với CellposeSAM"]
A_NAMES = ["log diện tích − trung vị ảnh", "log trung vị diện tích ảnh", "số nhân trong 50 px", "số nhân trong 100 px", "số nút trong 100 px"]
T66_FAM = {"H (hematoxylin)": "h_", "độ tối (dark)": "dark_", "OD trung bình": "odmean_", "đỏ − lục (rg)": "rg_", "lam − lục (bg)": "bg_"}


def t66_families():
    from tier66_kong import names66
    fam = {k: [i for i, n in enumerate(names66) if n.startswith(p)] for k, p in T66_FAM.items()}
    used = {i for v in fam.values() for i in v}; fam["kết cấu / phân bố (entropy, IQR, radial…)"] = [i for i in range(66) if i not in used]
    return fam


def build(a, tag):
    """Dựng lại ĐÚNG đầu vào lúc train cho nút train (dùng stats / PCA đã lưu của head)."""
    import torch
    from t156_advisor import feats, drop_branches, keep_r_parts, add_v5, load_stats, root
    from t76_gnn_context import aligned, joint_logp, conf_of, apply_pca
    a.save = a.sv; D = root(a); K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum()); Kt = K.iloc[:nt].reset_index(drop=True)
    ck = torch.load(D / tag / "fold0.pt", map_location="cpu", weights_only=False)
    d = aligned(a.oof, Kt, ["train"]); B = joint_logp(d); C = conf_of(d) / 4
    if ck.get("no_det"):
        C = C[:, :1]
    Z = apply_pca(np.load(D / "z_train.npy", mmap_mode="r"), D / tag / "pca.npz") if ck.get("pca") else np.asarray(np.load(D / "z_train.npy"), np.float32)
    M, NCs, R, _ = feats(D, Kt, slice(0, nt), B, load_stats(D / tag / "stats.npz"), ck["rings"], ck.get("img_ctx", False), Z, ck.get("m_rel", False), ck.get("a_src", "cellpose"))
    Z, M, R = drop_branches(ck.get("branches", "zmr"), Z, M, R)
    R = keep_r_parts(R, ck.get("r_parts", "zva"), Z.shape[1], B.shape[1])
    if ck.get("v5_in"):
        R = add_v5(R, B)
    return dict(D=D, Kt=Kt, d=d, B=B, C=C, Z=Z, M=M, NCs=NCs, R=R, ck=ck, Y=Kt.Y.to_numpy())


def groups_for(X):
    """Nhóm cột cần xáo: list (tên, [(mảng, chỉ số cột)]). Bỏ nhóm mà mọi cột đều = 0 (nhánh đã tắt)."""
    ck = X["ck"]; dz = X["Z"].shape[1]; nb = X["B"].shape[1]; img, mrel, v5 = ck.get("img_ctx"), ck.get("m_rel"), ck.get("v5_in")
    off = {}                                                                  # vị trí các khối trong M
    if img:
        o = 0 if mrel else 77
        off = dict(d=o, q=o + 77) if mrel else dict(abs=0, d=77, q=154)
    else:
        off = dict(abs=0)
    rz, rv, ra = (0, dz), (dz, dz + nb), (dz + nb, dz + nb + 5)
    rv5 = (dz + nb + 5, dz + nb + 5 + 17) if img else (0, 17)
    G = []

    def mcols(local):                                                         # cột M của các bản sao (tuyệt đối / so trong ảnh / hạng) của cột local (0..76)
        return [o + c for o in off.values() for c in local]
    G.append(("z UNI2-h tuyệt đối (PCA 64)", [("Z", list(range(dz)))]))
    if img:
        G.append(("z − TB ảnh (ngữ cảnh UNI2-h)", [("R", list(range(*rz)))]))
        G.append(("log p v5 − TB ảnh (ngữ cảnh v5)", [("R", list(range(*rv)))]))
        G.append(("A CellposeSAM (cả 5)" if ck.get("a_src", "cellpose") == "cellpose" else f"A {ck.get('a_src')} (cả 5)", [("R", list(range(*ra)))]))
        for k, nm in enumerate(A_NAMES):
            G.append((f"   A: {nm}", [("R", [ra[0] + k])]))
    if v5:
        G.append(("ý kiến v5 làm đầu vào (17)", [("R", list(range(*rv5)))]))
    G.append(("Tier66 (cả 66, mọi bản sao)", [("M", mcols(range(66)))]))
    for nm, idx in t66_families().items():
        G.append((f"   Tier66: {nm}", [("M", mcols(idx))]))
    G.append(("NuClick (cả 11, mọi bản sao + đầu vào Confidence)", [("M", mcols(range(66, 77))), ("NCs", list(range(11)))]))
    for k, nm in enumerate(NC_NAMES):
        G.append((f"   NuClick: {nm}", [("M", mcols([66 + k])), ("NCs", [k])]))
    G.append(("NuClick chỉ ở đầu vào Confidence (cổng)", [("NCs", list(range(11)))]))
    G.append(("p_tb v5 + logit det (Confidence + hợp nhất)", [("C", list(range(X["C"].shape[1])))]))
    out = []
    for nm, parts in G:
        if all(not np.any(X[arr][:, cols]) for arr, cols in parts if X.get(arr) is not None):
            continue                                                          # nhánh đã tắt (toàn 0) -> không cần đo
        out.append((nm, parts))
    return out


def perm(a):
    import torch
    from t156_advisor import AdvisorHead, run_model, cls_mix, logprior_t
    from t74_gnn_dedup import fold_map
    from t76_gnn_context import softmax
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu"); lp = logprior_t(dev)
    ann = pd.read_csv(ANN_DIR / "train.csv")[["image_filename", "x", "y", "width", "height", "class"]]; rows = []
    for tag in a.tags:
        t0 = time.time(); X = build(a, tag); G = groups_for(X); fold_img = X["Kt"].fold.to_numpy()
        print(f"\n######## {tag}: {len(G)} nhóm đặc trưng × {a.nrep} lần xáo × {N_FOLDS} fold (dựng đặc trưng {time.time() - t0:.0f}s)", flush=True)
        for f in range(N_FOLDS):
            ck = torch.load(X["D"] / tag / f"fold{f}.pt", map_location="cpu", weights_only=False)
            model = AdvisorHead(**{k: ck[k] for k in ("dz", "dm", "dc", "dr", "d", "fuse", "drop", "clip")}).to(dev); model.load_state_dict(ck["state"])
            ho = np.flatnonzero(fold_img == f); dh = X["d"].iloc[ho].reset_index(drop=True); gts = ann[ann.image_filename.isin(set(dh.image_filename))]
            arrs = {k: X[k] for k in ("Z", "M", "NCs", "C", "R")}

            def score(A):
                L = run_model(model, A["Z"], A["M"], A["NCs"], A["C"], A["R"], X["B"], lp, ho, dev)
                return fold_map(dh, cls_mix(L, X["B"][ho]), gts, a)
            base = score(arrs); base_v5 = fold_map(dh, softmax(X["B"][ho]), gts, a)
            print(f"== fold {f}: mAP head {base:.4f} (checkpoint {ck['map']:.4f}) | v5 {base_v5:.4f} | head − v5 {base - base_v5:+.4f}", flush=True)
            rows.append(dict(tag=tag, fold=f, nhom="(head − v5)", dong_gop=base - base_v5))
            for gi, (nm, parts) in enumerate(G):
                vals = []
                for r in range(a.nrep):
                    rng = np.random.default_rng(1000 * f + 10 * gi + r); p = rng.permutation(ho); A = dict(arrs)
                    for arr, cols in parts:
                        if A[arr] is None:
                            continue
                        Xa = A[arr] if A[arr] is not arrs[arr] else np.array(arrs[arr], np.float32, copy=True)
                        Xa[np.ix_(ho, cols)] = arrs[arr][np.ix_(p, cols)]; A[arr] = Xa
                    vals.append(base - score(A))
                rows.append(dict(tag=tag, fold=f, nhom=nm, dong_gop=float(np.mean(vals))))
                print(f"   {nm:58s} đóng góp {np.mean(vals):+.4f} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "t166_perm.csv", index=False)
    print("\n================ BẢNG ĐÓNG GÓP (mAP gốc − mAP khi xáo; TB 5 fold; > 0 = head dùng đặc trưng) ================", flush=True)
    for tag, g in df.groupby("tag", sort=False):
        t = g.groupby("nhom", sort=False).dong_gop.agg(["mean", "std", lambda s: f"{(s > 0).sum()}/{len(s)}"]); t.columns = ["dong_gop_TB", "sd_fold", "fold>0"]
        print(f"\n--- {tag}\n" + t.to_string(float_format=lambda v: f"{v:+.4f}"), flush=True)
    print(f"-> {OUT / 't166_perm.csv'}\n=== DONE perm", flush=True)


def probe(a):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import StandardScaler
    from t156_advisor import rel_in_image, v5_in_feats, root, BG
    from t76_gnn_context import aligned, joint_logp, softmax, apply_pca, fit_pca
    from t90_group_tree import ctx_feats
    a.save = a.sv; D = root(a); K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum()); Kt = K.iloc[:nt].reset_index(drop=True)
    B = joint_logp(aligned(a.oof, Kt, ["train"])); Y = Kt.Y.to_numpy(); lab = Y != BG; fold = Kt.fold.to_numpy()
    T66 = np.asarray(np.load(D / "t66.npy", mmap_mode="r")[:nt], np.float32); NC = np.asarray(np.load(D / "nc.npy", mmap_mode="r")[:nt], np.float32)
    w = np.clip(softmax(B)[:, :BG].sum(1), 1e-3, None)
    pca = D / "t166_pca.npz"
    if not pca.exists():
        fit_pca(np.load(D / "z_train.npy", mmap_mode="r"), 64, pca)
    Z = apply_pca(np.load(D / "z_train.npy", mmap_mode="r"), pca)
    dT, qT = rel_in_image(Kt, T66, w); dN, qN = rel_in_image(Kt, NC, w)
    A = ctx_feats(Kt, np.load(D / "morph.npy", mmap_mode="r")[:nt].astype(np.float32))
    zr = np.zeros_like(Z)
    for _, idx in Kt.groupby("image_filename", sort=False).indices.items():
        ww = w[idx] / w[idx].sum(); zr[idx] = Z[idx] - ww @ Z[idx]
    V = v5_in_feats(B)
    G = {"ý kiến v5 (UNI2-h LoRA)": V, "z UNI2-h tuyệt đối": Z, "z − TB ảnh": zr, "Tier66 tuyệt đối": T66, "Tier66 so trong ảnh": np.c_[dT, qT],
         "NuClick tuyệt đối": NC, "NuClick so trong ảnh": np.c_[dN, qN], "A CellposeSAM": A, "toàn bộ hình thái (Tier66 + NuClick + A, mọi dạng)": np.c_[T66, dT, qT, NC, dN, qN, A]}
    ii = np.flatnonzero(lab); y = Y[ii]; ff = fold[ii]

    def prep(X):
        X = np.asarray(X, np.float64)[ii]; med = np.nanmedian(X, 0); X = np.where(np.isfinite(X), X, med); return np.nan_to_num(X)

    def cv_f1(X):
        pr = np.zeros(len(y), int)
        for f in range(N_FOLDS):
            tr, te = ff != f, ff == f; sc = StandardScaler().fit(X[tr])
            m = LogisticRegression(max_iter=2000, C=a.C, class_weight="balanced").fit(sc.transform(X[tr]), y[tr]); pr[te] = m.predict(sc.transform(X[te]))
        return f1_score(y, pr, average="macro"), (pr == y).mean()
    Vp = prep(V); f5, a5 = cv_f1(Vp); rows = []
    print(f"{len(ii)} nút train có nhãn | 8 lớp | hồi quy logistic, 5 fold theo slide | ý kiến v5 một mình: macro-F1 {f5:.4f} acc {a5:.4f}", flush=True)
    for nm, X in G.items():
        Xp = prep(X); f1, ac = cv_f1(Xp)
        f1v, acv = (f5, a5) if nm.startswith("ý kiến v5") else cv_f1(np.c_[Vp, Xp])
        rows.append(dict(nhom=nm, so_cot=Xp.shape[1], F1_mot_minh=f1, acc_mot_minh=ac, dF1_them_vao_v5=f1v - f5, dacc_them_vao_v5=acv - a5))
        print(f"   {nm:52s} một mình F1 {f1:.4f} | thêm vào v5: ΔF1 {f1v - f5:+.4f} Δacc {acv - a5:+.4f}", flush=True)
    t1 = pd.DataFrame(rows)
    # (3) UNI2-h đã mã hoá hình thái chưa? R² dự đoán từng đặc trưng từ z PCA 64 (Ridge, 5 fold theo slide, mọi nút train)
    targ = {f"NuClick: {n}": NC[:, k] for k, n in enumerate(NC_NAMES)}
    targ.update({f"A: {n}": A[:, k] for k, n in enumerate(A_NAMES[:4])})
    fam = t66_families(); targ.update({f"Tier66 TB nhóm {k}": np.nanmean(T66[:, v], 1) for k, v in fam.items()})
    rows = []; sub = np.random.default_rng(0).choice(nt, min(nt, a.nsub), replace=False)
    for nm, t in targ.items():
        ok = sub[np.isfinite(t[sub])]; yy = t[ok]; pr = np.zeros(len(ok))
        for f in range(N_FOLDS):
            tr, te = fold[ok] != f, fold[ok] == f; m = Ridge(alpha=10.0).fit(Z[ok][tr], yy[tr]); pr[te] = m.predict(Z[ok][te])
        r2 = 1 - ((yy - pr) ** 2).sum() / ((yy - yy.mean()) ** 2).sum(); rows.append(dict(dac_trung=nm, R2_tu_z_UNI2h=r2))
        print(f"   R² từ z UNI2-h -> {nm:40s} {r2:.3f}", flush=True)
    t2 = pd.DataFrame(rows)
    t1.to_csv(OUT / "t166_probe.csv", index=False); t2.to_csv(OUT / "t166_r2.csv", index=False)
    print("\n================ (1)(2) THÔNG TIN RIÊNG / THÊM ĐƯỢC NGOÀI v5 ================\n" + t1.to_string(index=False, float_format=lambda v: f"{v:+.4f}"), flush=True)
    print("\n================ (3) UNI2-h ĐÃ MÃ HOÁ ĐẶC TRƯNG? (R² cao = trùng) ================\n" + t2.to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)
    print("=== DONE probe", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("perm", "probe"):
        s = sub.add_parser(nm); s.add_argument("--sv", default="ms_bgT1"); s.add_argument("--oof", default="MS_bg_oofall"); s.add_argument("--alpha", type=float, default=1.25)
    sub.choices["perm"].add_argument("--tags", nargs="+", default=["adv_h_mrel_a_vk", "adv_h_mrel_r_vk"])
    sub.choices["perm"].add_argument("--nrep", type=int, default=2); sub.choices["perm"].add_argument("--device", default="cuda")
    sub.choices["probe"].add_argument("--C", type=float, default=0.5); sub.choices["probe"].add_argument("--nsub", type=int, default=60000)
    a = ap.parse_args(); {"perm": perm, "probe": probe}[a.cmd](a)
