"""NILM vs INFL: diện tích nhân, mật độ và đặc trưng viền nhân có giúp được THÊM so với v5 không? Trọng số do model tự học, không gán tay.
Đầu vào: cells_edge.csv (t85) + nuclei.csv (tính area_img = diện tích / trung vị nhân cùng ảnh, n50, n100). KHÔNG dùng area_rel vì cột đó tính từ nhãn GT NILM.
Cấu hình: 2 đặc trưng (area_img, n100) logistic | toàn bộ đặc trưng logistic | toàn bộ đặc trưng cây HistGradientBoosting | v5 + mỗi loại trên.
CV 5 fold THEO SLIDE trên train + val RIVA. Báo AUC (INFL dương), AUC trong từng slide, AP INFL. ĐIỀU KIỆN: tăng >= 0.02 ở cả CV và val so với v5.
Chạy:  python -u src/ablation_study/t88_nilm_infl_stack.py [--no_v5]   (--no_v5: chỉ đặc trưng tay, chạy được ở local)
Kết quả: <RIVA3_OUT>/t88_nilm_infl/results.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, load_annotations   # noqa: E402

RES = OUT / "t88_nilm_infl"
TWO = ["area_img", "n100"]
ALL = ["area", "area_img", "n50", "n100", "edge_contrast_rimg", "edge_grad_rimg", "edge_steep", "edge_cont", "edge_gap", "edge_cv", "solidity_r", "circ_r", "rough_r", "radial_cv", "h_cv", "lap_var_rimg", "dark_frac"]


def density(E):
    nuc = pd.read_csv(WORK / "nuclei.csv"); by = dict(iter(nuc[nuc.image_filename.isin(set(E.image))].groupby("image_filename"))); n50, n100, ai = np.full(len(E), np.nan), np.full(len(E), np.nan), np.full(len(E), np.nan)
    for im, idx in E.groupby("image", sort=False).indices.items():
        if im not in by:
            continue
        t = by[im]; tree = cKDTree(t[["cx", "cy"]].to_numpy()); C = t.set_index("nuc_id")[["cx", "cy"]].reindex(E.nuc_id.to_numpy()[idx]).to_numpy(); ok = ~np.isnan(C[:, 0]); m = float(t.area.median())
        n50[idx[ok]] = [len(x) - 1 for x in tree.query_ball_point(C[ok], 50)]; n100[idx[ok]] = [len(x) - 1 for x in tree.query_ball_point(C[ok], 100)]; ai[idx] = E.area.to_numpy()[idx] / m
    E["n50"], E["n100"], E["area_img"] = n50, n100, ai


def clf(kind):
    if kind == "lr":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
    return HGB(max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=1.0, random_state=0)


def score(m, X):
    return m.decision_function(X)


def within(d):
    v, w = [], []
    for _, g in d.groupby("slide"):
        n1, n0 = int(g.y.sum()), int((1 - g.y).sum())
        if n1 >= 5 and n0 >= 5:
            v.append(roc_auc_score(g.y, g.s)); w.append(n1 * n0)
    return float(np.average(v, weights=w)) if v else np.nan


def line(name, sp, d):
    return dict(model=name, set=sp, n=len(d), AUC=roc_auc_score(d.y, d.s), AUC_within=within(d), AP_INFL=AP(d.y, d.s))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--no_v5", action="store_true"); ap.add_argument("--edge", default=str(OUT / "t81_morph" / "cells_edge.csv")); ap.add_argument("--oof", default="MS_bg_oofall"); ap.add_argument("--base", default="MS_bg"); a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True); from t18_match_nodes import assign_folds
    E = pd.read_csv(a.edge); E = E[E.cls.isin(["NILM", "INFL"])].reset_index(drop=True); density(E); fold_of = assign_folds(load_annotations()); E["fold"] = E.image.map(fold_of).astype(int); E["y"] = (E.cls == "INFL").astype(int)
    has = np.ones(len(E), bool); Xv = None
    if not a.no_v5:
        from t87_rare_tutor import v5_all, CLASSES
        M = E.rename(columns=dict(image="image_filename")); S, has = v5_all(M, a.oof, a.base); Xv = S[:, CLASSES.index("INFL")] - S[:, CLASSES.index("NILM")]; print(f"có điểm v5: train {has[E.split == 'train'].mean():.1%}, val {has[E.split == 'val'].mean():.1%}", flush=True)
    E = E[has].reset_index(drop=True); Xv = None if Xv is None else Xv[has]; tr, va = np.flatnonzero(E.split == "train"), np.flatnonzero(E.split == "val"); y, fold = E.y.to_numpy(), E.fold.to_numpy(); print(f"train {len(tr)} tế bào, val {len(va)}", flush=True); rows = []
    if Xv is not None:
        rows += [line("v5", "CV", E.iloc[tr].assign(s=Xv[tr])), line("v5", "val", E.iloc[va].assign(s=Xv[va]))]
    cfg = [("2 đặc trưng · logistic", TWO, "lr", False), ("toàn bộ · logistic", ALL, "lr", False), ("toàn bộ · cây HGB", ALL, "hgb", False)]
    if Xv is not None:
        cfg += [("v5 + 2 đặc trưng · logistic", TWO, "lr", True), ("v5 + toàn bộ · logistic", ALL, "lr", True), ("v5 + toàn bộ · cây HGB", ALL, "hgb", True)]
    for name, F, kind, use in cfg:
        X = E[F].to_numpy(float); X = np.c_[X, Xv] if use else X; o = np.zeros(len(E))
        for g in np.unique(fold[tr]):
            a1, a2 = tr[fold[tr] != g], tr[fold[tr] == g]; o[a2] = score(clf(kind).fit(X[a1], y[a1]), X[a2])
        o[va] = score(clf(kind).fit(X[tr], y[tr]), X[va]); rows += [line(name, "CV", E.iloc[tr].assign(s=o[tr])), line(name, "val", E.iloc[va].assign(s=o[va]))]; print("xong:", name, flush=True)
    R = pd.DataFrame(rows); R.to_csv(RES / "results.csv", index=False, float_format="%.4f"); pd.set_option("display.width", 200); print("\n" + R.round(3).to_string(index=False)); print("->", RES, flush=True)
