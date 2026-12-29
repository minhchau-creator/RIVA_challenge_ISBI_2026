"""PHÂN TÍCH · bạch cầu quanh tế bào — chỉ so TRONG CÙNG ẢNH / CÙNG SLIDE (CPU ~1 phút). Dùng <WORK>/wbc_clusters.csv của T133
(nhân không nhãn đã phân cụm; cụm bạch cầu trung tính = 2, 8, 15 theo tên user đặt, đổi bằng --clusters).
Mỗi tế bào GT: số bạch cầu trung tính trong r = 150 / 300 / 600 px. Với cặp INFL vs X:
  toàn cục   : AUC trộn mọi slide (như T133b)
  trong ảnh  : AUC tính riêng từng ảnh có cả INFL và X, trung bình theo số cặp; % ảnh mà INFL có nhiều bạch cầu hơn (trung vị)
  trong slide: như trên nhưng theo slide
  tương đối  : số bạch cầu TRỪ trung bình của các tế bào GT cùng ảnh -> AUC trộn + logistic (mọi r) CV theo slide
Chạy:  bash -c "source configs/riva_env.sh && python -u src/ablation_study/an_wbc_within.py"
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, CLASSES, load_annotations, to_geom, slide_of   # noqa: E402

R = (150, 300, 600)


def auc(a, b):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]) if len(a) and len(b) else np.nan


def within(v, y, grp, c_pos, c_neg):
    """AUC trong từng nhóm (ảnh / slide), trung bình theo số cặp; % nhóm có trung vị lớp dương > lớp âm."""
    aucs, w, more, ng = [], [], 0, 0
    for g in np.unique(grp):
        m = grp == g; a, b = v[m & (y == c_pos)], v[m & (y == c_neg)]
        if len(a) and len(b):
            x = auc(a, b)
            if not np.isnan(x):
                aucs.append(x); w.append(len(a) * len(b)); ng += 1; more += np.median(a) > np.median(b)
    return (np.average(aucs, weights=w) if aucs else np.nan), ng, (100 * more / ng if ng else np.nan)


def main(a):
    W = pd.read_csv(WORK / "wbc_clusters.csv"); W = W[W.cluster.isin(a.clusters)]
    ann = load_annotations(); ann = ann[ann.split.isin(["train", "val"])].reset_index(drop=True); xy = to_geom(ann[["x", "y"]].to_numpy())
    print(f"[wbc] {len(W)} nhân bạch cầu trung tính (cụm {a.clusters}) trong {W.image_filename.nunique()} ảnh | {len(ann)} tế bào GT", flush=True)
    by = {f: cKDTree(g[["x", "y"]].to_numpy()) for f, g in W.groupby("image_filename")}; N = np.zeros((len(ann), len(R)))
    for f, ii in ann.groupby("image_filename").indices.items():
        if f in by:
            for k, r in enumerate(R):
                N[ii, k] = [len(v) for v in by[f].query_ball_point(xy[ii], r)]
    y = ann["class"].to_numpy(int); img = ann.image_filename.to_numpy(); sl = ann.image_filename.map(slide_of).to_numpy()
    Nrel = N - pd.DataFrame(N).groupby(img).transform("mean").to_numpy()
    print("[wbc] % tế bào có >= 1 bạch cầu trong 300 px: " + ", ".join(f"{c} {100 * np.mean(N[y == i, 1] > 0):.0f}%" for i, c in enumerate(CLASSES)), flush=True)
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rows = []; ci = CLASSES.index("INFL")
    for o in ("ASCUS", "LSIL", "NILM", "HSIL"):
        co = CLASSES.index(o); m = (y == ci) | (y == co)
        for k, r in enumerate(R):
            v = N[:, k]; wi, ni, pi = within(v, y, img, ci, co); ws, ns, ps = within(v, y, sl, ci, co)
            rows.append({"cặp": f"INFL vs {o}", "r px": r, "AUC toàn cục": auc(v[y == ci], v[y == co]), "AUC trong ảnh": wi, "số ảnh": ni,
                         "% ảnh INFL nhiều hơn": pi, "AUC trong slide": ws, "số slide": ns, "AUC tương đối (trừ TB ảnh)": auc(Nrel[y == ci, k], Nrel[y == co, k])})
        X = np.c_[N[m], Nrel[m]]; yy = (y[m] == ci).astype(int); pr = np.zeros(len(yy))
        for tr, te in GroupKFold(5).split(X, yy, sl[m]):
            pr[te] = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)).fit(X[tr], yy[tr]).predict_proba(X[te])[:, 1]
        rows.append({"cặp": f"INFL vs {o}", "r px": "gộp, CV slide", "AUC toàn cục": auc(pr[yy == 1], pr[yy == 0])})
    pd.set_option("display.width", 250)
    print("\n== AUC > .5 = quanh INFL có NHIỀU bạch cầu hơn\n" + pd.DataFrame(rows).round(3).to_string(index=False), flush=True)
    print("=== DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--clusters", type=int, nargs="+", default=[2, 8, 15]); main(ap.parse_args())
