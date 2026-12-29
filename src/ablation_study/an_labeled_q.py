"""THỬ · điểm 'ĐƯỢC GÁN NHÃN' từ nhân CellposeSAM (hình học + mật độ + NGOẠI HÌNH + mép ảnh) nhân vào conf: conf = det^α · p(c) · p_tb · q^δ.
Phát hiện local (2026-11-28): nhân được gán vs nhân không gán, HGB CV theo slide AUC .926 (trong ảnh .915); nhóm ngoại hình (độ nét / độ nhiễu
vùng quanh, độ đậm, vành bào tương) +.05 AUC. CÂU HỎI: có thêm gì ngoài det / p_tb không? (CPU ~10 phút, cần nuclei.csv của stage 0)
1) Đặc trưng mọi nhân (train / val / test-final). 2) HGB học trên nhân ảnh TRAIN (nhãn: GT <= 15 px; âm: > 40 px), OOF theo slide cho train,
   model toàn bộ train cho val / test. 3) Nút detector -> nhân gần nhất <= 12 px -> q (không có nhân: trung vị). 4) Ghi pred có plab *= q^δ.
Chạy:  bash -c "source configs/riva_env.sh && python -u src/ablation_study/an_labeled_q.py"
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, load_annotations, to_geom, load_image, slide_of   # noqa: E402

PREDS = ["MS_bg_t90_flat_allR_cw0", "MS_bgC_t90_flat_allR_cw0"]; DELTAS = (0.25, 0.5, 1.0, 2.0)
FEATS = ["area", "rel_area", "solidity", "ecc", "circ", "n50", "n100", "nn", "sharp", "rel_sharp", "lsd", "rel_lsd", "dark", "rel_dark",
         "blue", "rel_blue", "ring", "rel_ring", "ring_minus_nuc", "border"]


def feats_image(f, g):
    xy = g[["cx", "cy"]].to_numpy(); img = load_image(f).astype(np.float32); gray = img.mean(-1); H, W_ = gray.shape
    lap = ndi.laplace(ndi.gaussian_filter(gray, 1.0)); sharp = ndi.uniform_filter(lap ** 2, 31) - ndi.uniform_filter(lap, 31) ** 2
    lm = ndi.uniform_filter(gray, 31); lsd = np.sqrt(np.clip(ndi.uniform_filter(gray ** 2, 31) - lm ** 2, 0, None))
    ix = np.clip(xy[:, 0].astype(int), 0, W_ - 1); iy = np.clip(xy[:, 1].astype(int), 0, H - 1); r = np.sqrt(g.area.to_numpy() / np.pi)
    off = [(0, 0), (.5, 0), (-.5, 0), (0, .5), (0, -.5)]

    def smp(ch, k):
        return np.mean([ch[np.clip((iy + dy * r * k).astype(int), 0, H - 1), np.clip((ix + dx * r * k).astype(int), 0, W_ - 1)] for dx, dy in off], 0)
    dark = 255 - smp(gray, 1); blue = smp(img[..., 2], 1) / (smp(img[..., 0], 1) + 1)
    ring = np.mean([gray[np.clip((iy + dy * r * 1.8).astype(int), 0, H - 1), np.clip((ix + dx * r * 1.8).astype(int), 0, W_ - 1)] for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]], 0)
    tr = cKDTree(xy); n50 = np.array([len(v) - 1 for v in tr.query_ball_point(xy, 50)]); n100 = np.array([len(v) - 1 for v in tr.query_ball_point(xy, 100)])
    nn = tr.query(xy, 2)[0][:, 1] if len(xy) > 1 else np.full(len(xy), 500.0)
    df = pd.DataFrame(dict(image_filename=f, cx=xy[:, 0], cy=xy[:, 1], area=g.area.values, solidity=g.solidity.values, ecc=g.eccentricity.values,
                           circ=g.circularity.values, border=np.minimum.reduce([xy[:, 0], xy[:, 1], W_ - xy[:, 0], H - xy[:, 1]]),
                           sharp=np.log1p(np.clip(sharp[iy, ix], 0, None)), lsd=lsd[iy, ix], dark=dark, blue=blue, ring=ring, ring_minus_nuc=ring - (255 - dark), n50=n50, n100=n100, nn=nn))
    for c in ("area", "dark", "sharp", "blue", "lsd", "ring"):
        df[f"rel_{c}"] = df[c] - df[c].median()
    return df


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    t0 = time.time(); od = OUT / "labeled_q"; od.mkdir(parents=True, exist_ok=True); fc = od / "nuc_feats.csv"
    nuc = pd.read_csv(WORK / "nuclei.csv"); preds = {n: pd.read_csv(WORK / "stage4" / f"pred_{n}.csv") for n in PREDS if (WORK / "stage4" / f"pred_{n}.csv").exists()}
    need = set(pd.concat([p.image_filename for p in preds.values()])) | set(load_annotations().image_filename)
    if fc.exists():
        D = pd.read_csv(fc)
    else:
        rows = []; miss = 0
        for k, (f, g) in enumerate(nuc[nuc.image_filename.isin(need)].groupby("image_filename")):
            try:
                rows.append(feats_image(f, g))
            except (KeyError, FileNotFoundError):                               # ảnh test sơ bộ (chỉ có trên server) -> bỏ, không dùng cho bản nộp final
                miss += 1
            if (k + 1) % 200 == 0:
                print(f"[q] đặc trưng {k + 1} ảnh ({(time.time() - t0) / 60:.1f} phút)", flush=True)
        D = pd.concat(rows, ignore_index=True); D.to_csv(fc, index=False, float_format="%.4f"); print(f"[q] bỏ {miss} ảnh không có file ảnh", flush=True)
    ann = load_annotations(); gxy = to_geom(ann[["x", "y"]].to_numpy()); G = {f: gxy[i] for f, i in ann.groupby("image_filename").indices.items()}
    split = dict(zip(ann.image_filename, ann.split)); D["split"] = D.image_filename.map(split).fillna("test"); D["d_gt"] = np.inf
    for f, ii in D.groupby("image_filename").indices.items():
        if f in G:
            D.loc[D.index[ii], "d_gt"] = cKDTree(G[f]).query(D.loc[D.index[ii], ["cx", "cy"]].to_numpy())[0]
    tr = (D.split == "train") & ((D.d_gt <= 15) | (D.d_gt > 40)); y = (D.d_gt[tr] <= 15).astype(int).to_numpy(); Xtr = D.loc[tr, FEATS]
    grp = D.image_filename[tr].map(slide_of).to_numpy(); q = np.full(len(D), np.nan); oof = np.zeros(tr.sum())
    mk = lambda: HGB(max_depth=4, max_iter=300, learning_rate=0.05, min_samples_leaf=50, random_state=0)
    for a, b in GroupKFold(5).split(Xtr, y, grp):
        oof[b] = mk().fit(Xtr.iloc[a], y[a]).predict_proba(Xtr.iloc[b])[:, 1]
    print(f"[q] {tr.sum()} nhân train (gán {y.mean():.3f}) | AUC OOF theo slide {roc_auc_score(y, oof):.3f} ({(time.time() - t0) / 60:.1f} phút)", flush=True)
    full = mk().fit(Xtr, y); q[np.flatnonzero(tr)] = oof; rest = ~tr.to_numpy(); q[rest] = full.predict_proba(D.loc[rest, FEATS])[:, 1]
    v = (D.split == "val") & ((D.d_gt <= 15) | (D.d_gt > 40))
    print(f"[q] val (nhân, chưa học): AUC {roc_auc_score((D.d_gt[v] <= 15).astype(int), q[v.to_numpy()]):.3f}", flush=True)
    D["q"] = q; by = {f: (cKDTree(g[["cx", "cy"]].to_numpy()), g.q.to_numpy()) for f, g in D.groupby("image_filename")}
    for n, P in preds.items():
        qn = np.full(len(P), np.nan)
        for f, ii in P.groupby("image_filename").indices.items():
            if f in by:
                d, j = by[f][0].query(P.loc[P.index[ii], ["x", "y"]].to_numpy(float)); ok = d <= 12; qn[ii[ok]] = by[f][1][j[ok]]
        has = ~np.isnan(qn); qn[~has] = np.nanmedian(qn); vm = (P.split == "val").to_numpy() & ~P.source_gt.astype(bool).to_numpy(); lab = P.y_label.to_numpy() >= 0
        pl = P.plab.to_numpy(float); det = P.det_score.to_numpy(float)
        s_base = np.log(np.clip(det, 1e-6, 1)) * 1.25 + np.log(np.clip(pl, 1e-6, 1))
        print(f"[q] {n}: {has.mean():.1%} nút có nhân <= 12 px | val nút: AUC 'được gán' det^1.25·p_tb {roc_auc_score(lab[vm], s_base[vm]):.3f}"
              + " | + q^δ: " + ", ".join(f"δ{dl} {roc_auc_score(lab[vm], s_base[vm] + dl * np.log(np.clip(qn[vm], 1e-6, 1))):.3f}" for dl in DELTAS) + f" | q riêng {roc_auc_score(lab[vm], qn[vm]):.3f}", flush=True)
        for dl in DELTAS:
            Q = P.copy(); Q["plab"] = np.clip(pl * np.clip(qn, 1e-6, 1) ** dl, 1e-9, 1); Q.to_csv(WORK / "stage4" / f"pred_{n}_q{dl:g}.csv", index=False, float_format="%.6f")
    print(f"=== DONE ({(time.time() - t0) / 60:.1f} phút)", flush=True)


if __name__ == "__main__":
    main()
