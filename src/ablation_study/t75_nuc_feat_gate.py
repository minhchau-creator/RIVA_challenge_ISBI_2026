"""CỔNG THẬT cho 3 nhóm đặc trưng CHỈ TỪ NHÂN, so với CHÍNH v5 (không phải so với diện tích + độ tròn).
Câu hỏi: ghép đặc trưng nhân với logit của v5 có tách các cặp hay nhầm tốt hơn v5 một mình không?
  TEXTURE  : GLCM trên kênh hematoxylin trong nhân (contrast, homogeneity, energy, correlation)
  MEMBRANE : độ đậm vành nhân / lõi, độ sắc viền
  IOD      : tổng và trung bình độ đậm nhân, chia trung vị các nhân cùng ảnh (chống lệch nhuộm theo slide)
Tế bào = detection đã ghép GT. Train: MỌI ảnh train, logit v5 là OOF (pred_<--oof>, t62 --oof --oof_all). Val: logit v5 trung bình 5 fold (pred_<--base>).
Mỗi cặp (a, b): logistic train -> val trên [log p_b − log p_a] (v5) và [v5 + nhóm]; AUC val. Kèm 8 lớp: logistic đa lớp trên 8 log p (v5) vs + đặc trưng
-> macro-F1, accuracy, AP từng lớp (xếp hạng trên tế bào đã ghép) trên val.
Chạy:  python src/ablation_study/t75_nuc_feat_gate.py --oof MS_bg_oofall --base MS_bg --workers 8
Kết quả: <RIVA3_OUT>/t75_nuc_gate/{feats.csv, pairs.csv, multiclass.csv}
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, CLASSES, load_image, load_mask               # noqa: E402

N = len(CLASSES); NL = 16
GROUPS = {"TEXTURE": ["glcm_contrast", "glcm_homog", "glcm_energy", "glcm_corr"], "MEMBRANE": ["rim_core", "edge_sharp"], "IOD": ["iod_rel", "od_mean_rel"]}
PAIRS = [("LSIL", "HSIL"), ("NILM", "INFL"), ("INFL", "LSIL"), ("HSIL", "ASCH"), ("HSIL", "SCC"), ("ENDO", "SCC"), ("ENDO", "HSIL"), ("ASCUS", "LSIL")]


def image_feats(args):
    f, xy = args
    from skimage.color import rgb2hed
    from skimage.measure import regionprops
    from skimage.feature import graycomatrix, graycoprops
    nm = load_mask(f)
    if nm is None:
        return f, [None] * len(xy)
    img = load_image(f)
    H = np.clip(rgb2hed(img)[..., 0], 0, None).astype(np.float32)
    props = {r.label: r for r in regionprops(nm, intensity_image=H)}
    if not props:
        return f, [None] * len(xy)
    allh = H[nm > 0]; lo, hi = np.percentile(allh, 1), np.percentile(allh, 99)
    med_iod = np.median([r.intensity_mean * r.area for r in props.values()]); med_od = np.median([r.intensity_mean for r in props.values()])
    hs_full = ndimage.gaussian_filter(H, 1.0)
    out = []
    for x, y in xy:
        ix, iy = int(min(max(x, 0), nm.shape[1] - 1)), int(min(max(y, 0), nm.shape[0] - 1))
        i = nm[iy, ix]
        if i == 0:
            w = nm[max(0, iy - 8):iy + 9, max(0, ix - 8):ix + 9]; nz = w[w > 0]
            i = np.bincount(nz).argmax() if len(nz) else 0
        if i == 0 or i not in props or props[i].area < 30:
            out.append(None); continue
        y0, x0, y1, x1 = props[i].bbox; y0, x0 = max(0, y0 - 3), max(0, x0 - 3); y1, x1 = y1 + 3, x1 + 3
        m = nm[y0:y1, x0:x1] == i; h = H[y0:y1, x0:x1]; hs = hs_full[y0:y1, x0:x1]; hv = h[m]
        q = np.clip(((h - lo) / (hi - lo + 1e-9) * (NL - 1)).round(), 0, NL - 1).astype(np.uint8) + 1; q[~m] = 0
        G = graycomatrix(q, [1, 2], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=NL + 1, symmetric=True)[1:, 1:].astype(float)
        G = G / np.maximum(G.sum(axis=(0, 1), keepdims=True), 1)
        core = ndimage.binary_erosion(m, iterations=2); rim = m & ~core
        gm = np.hypot(*np.gradient(hs)); edge = m & ~ndimage.binary_erosion(m, iterations=1)
        out.append(dict(glcm_contrast=float(np.nanmean(graycoprops(G, "contrast"))), glcm_homog=float(np.nanmean(graycoprops(G, "homogeneity"))),
                        glcm_energy=float(np.nanmean(graycoprops(G, "energy"))), glcm_corr=float(np.nanmean(graycoprops(G, "correlation"))),
                        rim_core=h[rim].mean() / (h[core].mean() + 1e-6) if core.sum() > 5 else np.nan,
                        edge_sharp=gm[edge].mean() / (gm[core].mean() + 1e-6) if core.sum() > 5 else np.nan,
                        iod_rel=hv.sum() / med_iod, od_mean_rel=hv.mean() / med_od))
    return f, out


def load(name, split):
    d = pd.read_csv(WORK / "stage4" / f"pred_{name}.csv")
    d = d[(d.split == split) & ~d.source_gt.astype(bool) & (d.y_label >= 0)].reset_index(drop=True)
    L = d[[f"logit_{c}" for c in range(N)]].to_numpy(np.float64)
    L = L - np.log(np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True)) - L.max(1, keepdims=True)
    return d, L


def clf():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", default="MS_bg_oofall"); ap.add_argument("--base", default="MS_bg"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
    d_out = OUT / "t75_nuc_gate"; d_out.mkdir(parents=True, exist_ok=True)
    data = {}
    for split, name in (("train", a.oof), ("val", a.base)):
        d, L = load(name, split)
        t0 = time.time(); jobs = [(f, g[["x", "y"]].to_numpy()) for f, g in d.groupby("image_filename")]
        idx = {f: g.index.to_numpy() for f, g in d.groupby("image_filename")}
        F = pd.DataFrame(index=d.index, columns=sum(GROUPS.values(), []), dtype=float)
        with ProcessPoolExecutor(a.workers) as ex:
            for k, (f, res) in enumerate(ex.map(image_feats, jobs, chunksize=4)):
                for j, v in zip(idx[f], res):
                    if v is not None:
                        F.loc[j, list(v)] = list(v.values())
                if k % 100 == 0:
                    print(f"  {split}: {k}/{len(jobs)} ảnh ({time.time() - t0:.0f}s)", flush=True)
        print(f"{split}: {len(d)} tế bào đã ghép GT, có đặc trưng {F.notna().all(axis=1).mean():.1%} ({time.time() - t0:.0f}s)", flush=True)
        data[split] = (d, L, F)
    pd.concat([pd.concat([data[s][0][["image_filename", "x", "y", "y_label"]].assign(split=s), data[s][2]], axis=1) for s in data]).to_csv(d_out / "feats.csv", index=False)
    pd.set_option("display.width", 250)
    rows = []
    for an, bn in PAIRS:
        ai, bi = CLASSES.index(an), CLASSES.index(bn)
        sets = {}
        for s in ("train", "val"):
            d, L, F = data[s]; m = d.y_label.isin([ai, bi]).to_numpy()
            sets[s] = ((L[m, bi] - L[m, ai])[:, None], F[m], (d.y_label.to_numpy()[m] == bi))
        if sets["val"][2].sum() < 10 or (~sets["val"][2]).sum() < 10:
            continue
        r = dict(pair=f"{an}/{bn}", n_train=len(sets["train"][2]), n_val=len(sets["val"][2]))
        for gname, cols in [("v5", [])] + [(f"v5+{g}", c) for g, c in GROUPS.items()] + [("v5+ALL", sum(GROUPS.values(), []))]:
            X = {s: np.hstack([sets[s][0], sets[s][1][cols].to_numpy(float)]) if cols else sets[s][0] for s in sets}
            c = clf().fit(X["train"], sets["train"][2])
            r[gname] = roc_auc_score(sets["val"][2], c.predict_proba(X["val"])[:, 1])
        for g in [k for k in r if k.startswith("v5+")]:
            r[g + "_gain"] = r[g] - r["v5"]
        rows.append(r)
    P = pd.DataFrame(rows); P.to_csv(d_out / "pairs.csv", index=False, float_format="%.4f")
    print("\n== CẶP: AUC val khi train logistic trên train (OOF) -> val; v5 = chỉ [log p_b − log p_a]")
    print(P.round(4).to_string(index=False))
    mc = []
    for gname, cols in [("v5", [])] + [(f"v5+{g}", c) for g, c in GROUPS.items()] + [("v5+ALL", sum(GROUPS.values(), []))]:
        X = {s: np.hstack([data[s][1], data[s][2][cols].to_numpy(float)]) if cols else data[s][1] for s in data}
        y = {s: data[s][0].y_label.to_numpy().astype(int) for s in data}
        c = clf().fit(X["train"], y["train"]); Pv = c.predict_proba(X["val"]); cl = c.classes_
        r = dict(variant=gname, acc=float((cl[Pv.argmax(1)] == y["val"]).mean()), macro_f1=float(f1_score(y["val"], cl[Pv.argmax(1)], average="macro")))
        for k, cc in enumerate(cl):
            if (y["val"] == cc).any():
                r[f"AP_{CLASSES[cc]}"] = average_precision_score(y["val"] == cc, Pv[:, k])
        r["mAP_matched"] = float(np.mean([v for kk, v in r.items() if kk.startswith("AP_")]))
        mc.append(r)
    M = pd.DataFrame(mc); M.to_csv(d_out / "multiclass.csv", index=False, float_format="%.4f")
    print("\n== 8 LỚP (logistic đa lớp, train OOF -> val, tế bào đã ghép GT; mAP_matched = trung bình AP xếp hạng trên tế bào thật, KHÔNG phải mAP chấm thi)")
    print(M.round(4).to_string(index=False))
    print("->", d_out)
