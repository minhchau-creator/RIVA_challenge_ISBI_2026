"""T133b · Ngữ cảnh viêm có tách INFL khỏi ASCUS / LSIL không — kiểm tra ĐẦY ĐỦ hơn T133 (CPU ~2–5 phút, dùng lại <WORK>/wbc_clusters.csv).
Nhóm từ cluster_stats.csv: NHỎ (diện tích trung vị < --small_area và 'giống GT' < .4 = ứng viên bạch cầu / mảnh vụn) · TO (tế bào Bethesda không nhãn).
Đặc trưng mỗi tế bào GT: số nhân NHỎ / TO / từng cụm trong bán kính 75 / 150 / 300 / 600 px + CẢ ẢNH; tỉ lệ nhỏ / (nhỏ + to) ('độ viêm').
AUC từng đặc trưng + AUC GỘP (logistic trên mọi đặc trưng, CV 5 phần theo SLIDE) cho INFL vs ASCUS / LSIL / NILM.
Chạy:  python -u src/ablation_study/t133b_context_auc.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, CLASSES, load_annotations, to_geom, slide_of   # noqa: E402


def main(a):
    S = pd.read_csv(OUT / "t133_wbc_clusters" / "cluster_stats.csv"); K = len(S); nf = OUT / "t133_wbc_clusters" / a.names
    if nf.exists():                                                            # tên cụm do NGƯỜI đặt (xem gallery) -> nhóm theo tên
        N = pd.read_csv(nf); groups = {n: g.cluster.tolist() for n, g in N.groupby("name")}
    else:
        groups = {"small": S[(S.area_med < a.small_area) & (S.pct_giong_te_bao_GT < .4)].cluster.tolist(), "big": S[S.pct_giong_te_bao_GT >= .4].cluster.tolist()}
    small, big = groups.get(a.focus, []), [c for n, cs in groups.items() if n != a.focus for c in cs]
    print(f"[t133b] nhóm cụm: {groups}\n[t133b] nhóm TẬP TRUNG '{a.focus}': {small} | còn lại: {big}", flush=True)
    W = pd.read_csv(WORK / "wbc_clusters.csv"); ann = load_annotations(); ann = ann[ann.split.isin(["train", "val"])].reset_index(drop=True)
    gxy = to_geom(ann[["x", "y"]].to_numpy()); cname = ann["class"].map(dict(enumerate(CLASSES))).to_numpy(); by = {f: g for f, g in W.groupby("image_filename")}
    radii = [75, 150, 300, 600]; feats = {}
    cnt = {r: np.zeros((len(ann), K), np.float32) for r in radii}; whole = np.zeros((len(ann), K), np.float32)
    for f, idx in ann.groupby("image_filename").indices.items():
        g = by.get(f)
        if g is None:
            continue
        cl = g.cluster.to_numpy(); tr = cKDTree(g[["x", "y"]].to_numpy()); whole[idx] = np.bincount(cl, minlength=K)
        for r in radii:
            for i, nb in zip(idx, tr.query_ball_point(gxy[idx], r)):
                if nb:
                    cnt[r][i] = np.bincount(cl[nb], minlength=K)
    for nm, M in [*((f"r{r}", cnt[r]) for r in radii), ("ca_anh", whole)]:
        tot = M.sum(1)
        for gname, cs in groups.items():                                       # số nhân mỗi NHÓM (theo tên) + tỉ lệ trên tổng nhân nền
            v = M[:, cs].sum(1); feats[f"{gname}_{nm}"] = v; feats[f"tile_{gname}_{nm}"] = v / np.maximum(tot, 1)
    F = pd.DataFrame(feats); grp = ann.image_filename.map(slide_of).to_numpy(); rows = []
    for o in ("ASCUS", "LSIL", "NILM"):
        m = np.isin(cname, ["INFL", o]); y = (cname[m] == "INFL").astype(int); r = dict(cap=f"INFL vs {o}", n_INFL=int(y.sum()), n_khac=int((1 - y).sum()))
        aucs = {c: roc_auc_score(y, F.loc[m, c]) for c in F.columns}; best = max(aucs, key=lambda c: abs(aucs[c] - .5))
        r["dac_trung_tot_nhat"] = best; r["AUC_tot_nhat"] = aucs[best]
        X = np.c_[F.loc[m].to_numpy(), np.log1p(np.c_[cnt[300][m], whole[m]])]; pr = np.zeros(len(y))
        for tr_, te_ in GroupKFold(5).split(X, y, grp[m]):
            pr[te_] = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")).fit(X[tr_], y[tr_]).predict_proba(X[te_])[:, 1]
        r["AUC_gop_CV_slide"] = roc_auc_score(y, pr); rows.append(r)
        print(f"   {r['cap']:15s} | tốt nhất 1 đặc trưng: {best} AUC {aucs[best]:.3f} | GỘP mọi đặc trưng (CV theo slide) AUC {r['AUC_gop_CV_slide']:.3f}", flush=True)
    pd.set_option("display.width", 220)
    T = pd.DataFrame({c: {o: roc_auc_score((cname[np.isin(cname, ['INFL', o])] == 'INFL').astype(int), F.loc[np.isin(cname, ['INFL', o]), c]) for o in ("ASCUS", "LSIL", "NILM")} for c in F.columns}).T
    print("\n== AUC từng đặc trưng (> .5 = INFL có NHIỀU hơn)\n" + T.round(3).to_string(), flush=True)
    cols = [c for c in F.columns if c.startswith(f"{a.focus}_") or c.startswith(f"tile_{a.focus}_")]
    print(f"\n== TRUNG BÌNH theo lớp, nhóm '{a.focus}'\n" + F.assign(lop=cname).groupby("lop")[cols].mean().reindex(CLASSES).round(2).to_string(), flush=True)
    print(f"\n== % tế bào có >= 1 nhân nhóm '{a.focus}' trong 150 px / trong cả ảnh\n" + F.assign(lop=cname).groupby("lop")[[f"{a.focus}_r150", f"{a.focus}_ca_anh"]].agg(lambda v: (v > 0).mean()).reindex(CLASSES).round(2).to_string(), flush=True)
    print("=== DONE T133b", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--small_area", type=float, default=250.0)
    ap.add_argument("--names", default="cluster_names.csv", help="file tên cụm (cluster,name) trong t133_wbc_clusters/; không có -> chia nhỏ / to theo diện tích")
    ap.add_argument("--focus", default="neutrophil", help="nhóm in chi tiết (ví dụ neutrophil, rbc)")
    main(ap.parse_args())
