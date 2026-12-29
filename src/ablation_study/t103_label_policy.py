"""T103 · BÁC SĨ CHỌN TẾ BÀO NÀO ĐỂ GÁN NHÃN? (ý của thầy: học 'thói quen gán nhãn' để xếp tế bào thật-nhưng-không-gán xuống dưới).
Chỉ CPU, chỉ phân tích (không tạo bản nộp). Dùng nút của t76/<save>/keepers.csv (train: dự đoán OOF; val: detector out-of-sample).
Ba nhóm nút trong mỗi ảnh:
  L  = nút được gán nhãn (ghép GT)
  U  = nút KHÔNG gán nhãn nhưng 'trông như tế bào thật': có nhân CellposeSAM, diện tích nhân trong khoảng p5–p95 của nhân L, cách mọi GT > 40 px
  Uh = U có p_tb (plab v5) >= trung vị plab của L  -> đúng nhóm FP đang chen lên trên TP
Phần 1: chính sách cấp ẢNH (số GT / ảnh có cố định không, có phụ thuộc mật độ không).
Phần 2: AUC từng đặc trưng 'thói quen' L vs U, L vs Uh: gộp + TRONG TỪNG ẢNH (trung vị) — train và val (đặc trưng không phụ thuộc model nên phải nhất quán 2 tập).
Phần 3: đặc trưng có THÊM thông tin so với p_tb không: trên val, HGB đoán 'được gán nhãn' cho MỌI nút, CV 5 phần theo slide;
        [logit p_tb, logit det] vs + đặc trưng thói quen -> AUC, AP, AUC trong ảnh.
Đặc trưng: mép ảnh, độ nét (log var Laplacian 48 px) tuyệt đối / so với ảnh, khoảng cách tới nút / nhân gần nhất, số nhân trong 30 / 60 px,
           diện tích ô Voronoi của nhân (log), nhân chạm nhân khác, kích thước nhân so với ảnh, độ đậm nhân so với ảnh (t90_dark nếu có),
           thứ hạng p_tb trong ảnh, hậu nghiệm GMM 2 thành phần theo ảnh (CPF của PWOOD), số nút / ảnh, p bất thường, p lớn nhất.
Chạy:  python -u src/ablation_study/t103_label_policy.py   -> <OUT>/t103_label_policy/{feats.csv, auc.csv, top_feats.png}
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import WORK, OUT, ANN_DIR, SEED, slide_of, load_image, load_mask   # noqa: E402
from t76_gnn_context import aligned, BG                                         # noqa: E402
from t93_endo_mask import instance_at                                           # noqa: E402

S = 1024
POLICY = ["border", "sharp", "sharp_rel", "nn_node", "nn_nuc", "n_nuc30", "n_nuc60", "vor_area", "touch", "area_rel", "od_rel", "blue_rel",
          "plab_rank", "gmm_post", "n_nodes_img", "p_abn", "p_max"]
ABN = [3, 4, 5, 6, 7]                                                           # ASCUS LSIL HSIL ASCH SCC (thứ tự CLASSES: NILM ENDO INFL ASCUS LSIL HSIL ASCH SCC)


def lo(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def image_feats(f, idx, K, P, nuc):
    """Đặc trưng thói quen cho các nút idx của ảnh f."""
    xy = K[["x", "y"]].to_numpy(float)[idx]; n = len(idx); o = {k: np.full(n, np.nan) for k in POLICY}
    o["border"] = np.minimum.reduce([xy[:, 0], xy[:, 1], S - xy[:, 0], S - xy[:, 1]])
    g = cv2.cvtColor(load_image(f), cv2.COLOR_RGB2GRAY).astype(np.float32); lap = cv2.Laplacian(g, cv2.CV_32F)
    for k, (x, y) in enumerate(xy.astype(int)):
        w = lap[max(y - 24, 0):y + 24, max(x - 24, 0):x + 24]; o["sharp"][k] = np.log(w.var() + 1e-3)
    o["sharp_rel"] = o["sharp"] - np.median(o["sharp"])
    o["nn_node"] = cKDTree(xy).query(xy, 2)[0][:, 1] if n > 1 else np.full(n, S)
    o["n_nodes_img"] = np.full(n, n)
    pl = P["plab"][idx]; o["plab_rank"] = (np.argsort(np.argsort(pl)) + 0.5) / n
    if n >= 6:
        z = lo(pl)[:, None]
        try:
            gm = GaussianMixture(2, random_state=SEED, means_init=[[z.min()], [z.max()]]).fit(z); o["gmm_post"] = gm.predict_proba(z)[:, int(np.argmax(gm.means_[:, 0]))]
        except Exception:
            pass
    pc = P["pc"][idx]; o["p_abn"] = pc[:, ABN].sum(1); o["p_max"] = pc.max(1)
    if nuc is None or len(nuc) < 3:
        return o
    C = nuc[["cx", "cy"]].to_numpy(); tr = cKDTree(C)
    d2, j2 = tr.query(xy, 2); own = d2[:, 0] <= 10                                     # nhân của chính nút (nếu tâm cách <= 10 px)
    o["nn_nuc"] = np.where(own, d2[:, 1], d2[:, 0])
    o["n_nuc30"] = [len(v) for v in tr.query_ball_point(xy, 30)]; o["n_nuc60"] = [len(v) for v in tr.query_ball_point(xy, 60)]
    gy, gx = np.mgrid[2:S:4, 2:S:4]; lab = tr.query(np.c_[gx.ravel(), gy.ravel()])[1]   # Voronoi xấp xỉ trên lưới 4 px
    va = np.bincount(lab, minlength=len(C)) * 16.0; o["vor_area"] = np.log(va[tr.query(xy)[1]] + 1)
    med = np.log(nuc.area.median()); o["area_rel"] = np.where(own, np.log(nuc.area.to_numpy()[j2[:, 0]]) - med, np.nan)
    m = load_mask(f)
    if m is not None:
        for k, (x, y) in enumerate(xy):
            i = instance_at(m, x, y)
            if i == 0:
                continue
            y0, y1, x0, x1 = max(int(y) - 60, 0), min(int(y) + 61, S), max(int(x) - 60, 0), min(int(x) + 61, S); c = m[y0:y1, x0:x1]
            ring = binary_dilation(c == i, iterations=2) & (c != i); o["touch"][k] = float((c[ring] > 0).any())
    return o


def auc_in_image(v, y, img):
    """Trung vị AUC trong từng ảnh có >= 3 mẫu mỗi nhóm."""
    r = []
    for _, ix in pd.Series(np.arange(len(y))).groupby(img).indices.items():
        a, b = y[ix], v[ix]; ok = ~np.isnan(b)
        if (a[ok] == 1).sum() >= 3 and (a[ok] == 0).sum() >= 3:
            r.append(roc_auc_score(a[ok], b[ok]))
    return (np.median(r), len(r)) if r else (np.nan, 0)


def compare(F, mask_pos, mask_neg, tag):
    rows = []
    for k in POLICY + ["plab", "det"]:
        sel = mask_pos | mask_neg; y = mask_pos[sel].astype(int); v = F[k].to_numpy()[sel]; ok = ~np.isnan(v)
        if ok.sum() < 50 or len(np.unique(y[ok])) < 2:
            continue
        ai, ni = auc_in_image(v, y, F.image_filename.to_numpy()[sel])
        rows.append(dict(cmp=tag, feat=k, auc_pool=roc_auc_score(y[ok], v[ok]), auc_img=ai, n_img=ni, mean_pos=np.nanmean(v[y == 1]), mean_neg=np.nanmean(v[y == 0])))
    return rows


def main(a):
    D = WORK / "t76" / a.save; R = OUT / "t103_label_policy"; R.mkdir(parents=True, exist_ok=True)
    K = pd.read_csv(D / "keepers.csv"); K["r"] = np.arange(len(K)); K = K[K.split.isin(["train", "val"])].reset_index(drop=True)   # r = dòng trong morph.npy / t90_dark.npy
    parts = []
    for sp, name in (("train", a.oof), ("val", a.base)):
        Ks = K[K.split == sp].reset_index(drop=True); d = aligned(name, Ks, [sp])
        L = d[[f"logit_{c}" for c in range(BG)]].to_numpy(np.float64); pc = np.exp(L - L.max(1, keepdims=True)); pc /= pc.sum(1, keepdims=True)
        parts.append((Ks, dict(plab=d.plab.to_numpy(float), det=d.det_score.to_numpy(float), pc=pc)))
    Kall = pd.concat([k for k, _ in parts], ignore_index=True)
    M = np.load(D / "morph.npy"); mrow = Kall.r.to_numpy()
    dark = np.load(D / "t90_dark.npy") if (D / "t90_dark.npy").exists() else None
    nuc = pd.read_csv(WORK / "nuclei.csv", usecols=["image_filename", "cx", "cy", "area"]); nuc = dict(tuple(nuc[nuc.image_filename.isin(set(Kall.image_filename))].groupby("image_filename")))
    gt = pd.concat([pd.read_csv(ANN_DIR / f"{s}.csv").assign(split=s) for s in ("train", "val")], ignore_index=True)
    feats = []
    for Ks, P in parts:
        groups = list(Ks.groupby("image_filename", sort=False).indices.items()); F = pd.DataFrame(index=range(len(Ks)), columns=POLICY, dtype=float)
        for n, (f, idx) in enumerate(groups):
            o = image_feats(f, idx, Ks, P, nuc.get(f))
            for k, v in o.items():
                F.loc[idx, k] = v
            if (n + 1) % 100 == 0 or n + 1 == len(groups):
                print(f"[t103] {Ks.split.iloc[0]}: ảnh {n + 1}/{len(groups)}", flush=True)
        F["plab"], F["det"] = P["plab"], P["det"]; feats.append(F)
    F = pd.concat(feats, ignore_index=True); F = pd.concat([Kall[["node_id", "image_filename", "split", "x", "y", "Y"]], F], axis=1)
    if dark is not None:
        F["od_rel"] = dark[mrow, 1]; F["blue_rel"] = dark[mrow, 3]
    has = M[mrow, 6] > 0
    # khoảng cách tới GT gần nhất
    F["d_gt"] = np.inf
    for f, ix in F.groupby("image_filename").indices.items():
        g = gt[gt.image_filename == f]
        if len(g):
            F.loc[F.index[ix], "d_gt"] = cKDTree(g[["x", "y"]].to_numpy()).query(F[["x", "y"]].to_numpy()[ix])[0]
    lab = (F.Y < BG).to_numpy()
    st = json.loads((WORK / "morph_stats.json").read_text()); la = M[mrow, 0] * st["std"][0] + st["mean"][0]
    lo_a, hi_a = np.percentile(la[lab & has], [5, 95])
    U = (~lab) & has & (la >= lo_a) & (la <= hi_a) & (F.d_gt.to_numpy() > 40); DUP = (~lab) & (F.d_gt.to_numpy() <= 33)
    F["group"] = np.select([lab, U, DUP], ["L", "U", "dup"], "other")
    for sp in ("train", "val"):
        s = (F.split == sp).to_numpy(); thr = np.median(F.plab[s & lab])
        F.loc[s & U & (F.plab.to_numpy() >= thr), "group"] = "Uh"
        print(f"\n[{sp}] nút {s.sum()}: L {np.sum(s & lab)} | U {np.sum(s & U)} (trong đó Uh, plab >= {thr:.2f}: {np.sum(s & (F.group == 'Uh').to_numpy())}) | bản trùng <=33 px {np.sum(s & DUP)} | khác {np.sum(s & (F.group == 'other').to_numpy())}", flush=True)
    F.to_csv(R / "feats.csv", index=False, float_format="%.4f")

    # ---- Phần 1: chính sách cấp ảnh
    print("\n== Phần 1: cấp ẢNH", flush=True)
    for sp in ("train", "val"):
        g = F[F.split == sp].groupby("image_filename").agg(nL=("group", lambda v: (v == "L").sum()), nU=("group", lambda v: v.isin(["U", "Uh"]).sum()), nn=("Y", "size"))
        g["frac"] = g.nL / (g.nL + g.nU).clip(lower=1)
        print(f"[{sp}] {len(g)} ảnh | số nút được gán / ảnh p10/50/90 = {np.percentile(g.nL, [10, 50, 90]).round(1)} | tỉ lệ được gán trong (L+U) p10/50/90 = {np.percentile(g.frac, [10, 50, 90]).round(2)}"
              f" | Spearman(số L, số L+U) = {spearmanr(g.nL, g.nL + g.nU)[0]:.2f} | Spearman(tỉ lệ, số L+U) = {spearmanr(g.frac, g.nL + g.nU)[0]:.2f}", flush=True)

    # ---- Phần 2: AUC từng đặc trưng
    rows = []
    for sp in ("train", "val"):
        s = (F.split == sp).to_numpy(); grp = F.group.to_numpy()
        rows += [dict(split=sp, **r) for r in compare(F[s].reset_index(drop=True), grp[s] == "L", np.isin(grp[s], ["U", "Uh"]), "L vs U")]
        rows += [dict(split=sp, **r) for r in compare(F[s].reset_index(drop=True), grp[s] == "L", grp[s] == "Uh", "L vs Uh")]
    A = pd.DataFrame(rows); A.to_csv(R / "auc.csv", index=False, float_format="%.3f")
    piv = A.pivot_table(index="feat", columns=["cmp", "split"], values="auc_img"); piv["lech_val"] = (piv[("L vs Uh", "val")] - 0.5).abs()
    pd.set_option("display.width", 220); print("\n== Phần 2: AUC TRONG TỪNG ẢNH (trung vị; > .5 = nhóm được gán có giá trị cao hơn). Cần: lệch xa .5 VÀ cùng chiều train / val", flush=True)
    print(piv.sort_values("lech_val", ascending=False).drop(columns="lech_val").round(3).to_string(), flush=True)

    # ---- Phần 3: thông tin THÊM so với p_tb (val, mọi nút, CV theo slide)
    v = F[F.split == "val"].reset_index(drop=True); y = (v.Y < BG).to_numpy().astype(int); grp = v.image_filename.map(slide_of).to_numpy()
    sets = {"p_tb + det": ["lp", "ld"], "p_tb + det + thói quen (không mô hình)": ["lp", "ld"] + [c for c in POLICY if c not in ("plab_rank", "gmm_post", "p_abn", "p_max")],
            "p_tb + det + tất cả": ["lp", "ld"] + POLICY}
    v["lp"], v["ld"] = lo(v.plab.to_numpy()), lo(v.det.to_numpy())
    print("\n== Phần 3: đoán 'được gán nhãn' cho mọi nút val (CV 5 phần theo slide)", flush=True)
    for nm, cols in sets.items():
        q = np.zeros(len(v))
        for tr, te in GroupKFold(5).split(v, groups=grp):
            q[te] = HGB(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=100, random_state=SEED).fit(v[cols].to_numpy(float)[tr], y[tr]).predict_proba(v[cols].to_numpy(float)[te])[:, 1]
        print(f"   {nm:42s} AUC {roc_auc_score(y, q):.4f} | AP {average_precision_score(y, q):.4f} | AUC trong ảnh {auc_in_image(q, y, v.image_filename.to_numpy())[0]:.4f}", flush=True)

    # ---- hình: 6 đặc trưng lệch nhất (val, L vs Uh)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    top = piv.sort_values("lech_val", ascending=False).index[:6]; fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    vv = F[(F.split == "val") & F.group.isin(["L", "Uh"])]
    for k, f in enumerate(top):
        x = ax.flat[k]
        for gname, col in (("L", "#2a78d6"), ("Uh", "#d98a12")):
            z = vv[vv.group == gname][f].dropna(); x.hist(z, bins=40, density=True, alpha=.55, color=col, label=f"{gname} (n={len(z)})")
        x.set_title(f"{f}: AUC trong ảnh {piv.loc[f, ('L vs Uh', 'val')]:.2f}"); x.legend()
    fig.suptitle("val: nút được gán (L) vs tế bào thật không gán, p_tb cao (Uh)"); fig.tight_layout(); fig.savefig(R / "top_feats.png", dpi=110)
    print(f"\n-> {R}/feats.csv, auc.csv, top_feats.png", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--save", default="ms_bg"); ap.add_argument("--oof", default="MS_bg_oofall"); ap.add_argument("--base", default="MS_bg")
    main(ap.parse_args())
