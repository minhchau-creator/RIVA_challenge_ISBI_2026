"""T115 · BÁO CÁO CHI TIẾT: RECALL của RT-DETR hiện tại + HIỆU QUẢ PHÂN LOẠI (v5 vs v6) trên val (CPU, ~5 phút).
A. RECALL
  A1  detector thô (raw_<--raw>): recall theo lớp ở 5 / 10 / 15 / 25 / 33 px.
  A2  recall theo NGƯỠNG điểm det: GT có detection trong 15 px với score >= t (t = .01 .03 .05 .1 .2 .3 .5) -> bao nhiêu GT chỉ được bắt ở điểm thấp.
  A3  THỨ HẠNG của detection đúng trong ảnh (theo score): nằm trong top 50 / 100 / 150 / 300 / 500 -> ảnh hưởng của các giới hạn (keepers 150, bộ chấm 100 / lớp / ảnh).
  A4  sai số vị trí: trung vị, p90 (px); tỉ lệ đạt IoU >= .5 / .75 / .95 (box 100: <= 33.3 / 14.3 / 2.56 px).
  A5  recall QUA TỪNG BƯỚC của pipeline: detector -> gộp 16 px (t51 merge) -> dòng nộp cuối (top-8 lớp, dedup 8, tối đa 100 dòng / lớp / ảnh):
      'có dòng bất kỳ lớp' và 'có dòng ĐÚNG lớp' trong 15 / 33 px.
  A6  recall theo độ dày (số GT trong 40 px) và theo slide.
B. PHÂN LOẠI (trên detection đã ghép GT, Hungarian <= 15 px) — v5 và v6, τ = 0 (argmax lâm sàng) và τ = 1 (bản nộp)
  B1  từng lớp: precision / recall / F1 (argmax), top-2, top-3, AUC một-chọi-tất-cả.
  B2  ma trận nhầm lẫn v6 τ=0 (% theo hàng GT).
  B3  AUC từng CẶP lớp (p_b / (p_a + p_b) trên tế bào a, b) v5 vs v6.
  B4  theo TẦNG CÂY Bethesda: tầng 1 {bình thường: NILM, INFL} / {thấp: ASCUS, LSIL} / {cao: HSIL, ASCH, SCC} / {ENDO}; tầng 2 trong từng nhóm.
  B5  theo slide: acc v5 -> v6.
Chạy:  python -u src/ablation_study/t115_report.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, ANN_DIR, CLASSES, to_geom, to_label, slide_of   # noqa: E402
from t51_submit import load_probs, adjust, class_prior, merge_groups, make_rows   # noqa: E402

N = len(CLASSES); C = {c: i for i, c in enumerate(CLASSES)}
GROUPS = {"binh_thuong": ["NILM", "INFL"], "thap": ["ASCUS", "LSIL"], "cao": ["HSIL", "ASCH", "SCC"], "ENDO": ["ENDO"]}
PAIRS = [("NILM", "INFL"), ("INFL", "LSIL"), ("LSIL", "ASCUS"), ("NILM", "ASCUS"), ("INFL", "ASCUS"), ("LSIL", "HSIL"), ("HSIL", "ASCH"),
         ("HSIL", "SCC"), ("ENDO", "HSIL"), ("ENDO", "SCC"), ("ASCH", "SCC"), ("ASCUS", "ASCH")]
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)


def nn_dist(img_q, xy_q, img_r, xy_r, ret_idx=False):
    d, j = np.full(len(xy_q), np.inf), np.full(len(xy_q), -1)
    r_by = pd.Series(np.arange(len(img_r))).groupby(np.asarray(img_r)).indices
    for f, idx in pd.Series(np.arange(len(img_q))).groupby(np.asarray(img_q)).indices.items():
        if f in r_by:
            rr = r_by[f]; dd, jj = cKDTree(xy_r[rr]).query(xy_q[idx]); d[idx], j[idx] = dd, rr[jj]
    return (d, j) if ret_idx else d


def per_class(mask_fn, gc, label):
    return {CLASSES[c]: mask_fn(gc == c) for c in range(N)} | {"TỔNG": mask_fn(np.ones_like(gc, bool))}


def main(a):
    ann = pd.read_csv(ANN_DIR / "val.csv"); gxy = to_geom(ann[["x", "y"]].to_numpy()); gc = ann["class"].to_numpy().astype(int); gimg = ann.image_filename.to_numpy()
    crowd = np.zeros(len(ann), int)
    for _, idx in ann.groupby("image_filename").indices.items():
        crowd[idx] = [len(v) - 1 for v in cKDTree(gxy[idx]).query_ball_point(gxy[idx], 40)]
    # ===================== A. RECALL
    raw = pd.read_csv(WORK / f"raw_{a.raw}.csv"); raw = raw[raw.image_filename.isin(set(gimg))].reset_index(drop=True); rxy = raw[["x", "y"]].to_numpy(float)
    raw["rank"] = raw.groupby("image_filename").score.rank(ascending=False, method="first")
    d, j = nn_dist(gimg, gxy, raw.image_filename.to_numpy(), rxy, True)
    # detection 'đúng' của GT = điểm cao nhất trong 15 px (không chỉ gần nhất)
    best_sc, best_rank = np.zeros(len(ann)), np.full(len(ann), np.inf)
    r_by = raw.groupby("image_filename").indices
    for i in range(len(ann)):
        rr = r_by.get(gimg[i])
        if rr is None:
            continue
        near = rr[np.hypot(*(rxy[rr] - gxy[i]).T) <= 15]
        if len(near):
            k = near[np.argmax(raw.score.to_numpy()[near])]; best_sc[i], best_rank[i] = raw.score.iloc[k], raw["rank"].iloc[k]
    print(f"== A. RECALL — detector raw_{a.raw}: {len(raw) / raw.image_filename.nunique():.0f} điểm / ảnh, {len(ann)} GT val", flush=True)
    t = pd.DataFrame({r: per_class(lambda m: np.mean(d[m] <= r), gc, "") for r in (5, 10, 15, 25, 33)}); t.columns = [f"@{r}px" for r in t.columns]
    t.insert(0, "n_GT", list(np.bincount(gc, minlength=N)) + [len(gc)]); print("\n[A1] recall theo bán kính:\n" + t.round(3).to_string(), flush=True)
    t = pd.DataFrame({f">={s}": per_class(lambda m: np.mean(best_sc[m] >= s), gc, "") for s in (0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5)})
    print("\n[A2] recall@15 px khi chỉ giữ detection có score >= t:\n" + t.round(3).to_string(), flush=True)
    t = pd.DataFrame({f"top{k}": per_class(lambda m: np.mean(best_rank[m] <= k), gc, "") for k in (50, 100, 150, 300, 500)})
    print("\n[A3] detection đúng nằm trong top-k điểm của ảnh (recall@15):\n" + t.round(3).to_string(), flush=True)
    t = pd.DataFrame({"tv_px": per_class(lambda m: np.median(d[m]), gc, ""), "p90_px": per_class(lambda m: np.quantile(d[m], .9), gc, ""),
                      "IoU>=.5": per_class(lambda m: np.mean(d[m] <= 33.3), gc, ""), "IoU>=.75": per_class(lambda m: np.mean(d[m] <= 14.3), gc, ""),
                      "IoU>=.95": per_class(lambda m: np.mean(d[m] <= 2.56), gc, "")})
    print("\n[A4] sai số vị trí (tới điểm detector gần nhất):\n" + t.round(3).to_string(), flush=True)
    # A5: qua pipeline (v6)
    base, P = load_probs([a.v6]); P = adjust(P, 1.0, 0.0, None, class_prior()); v = (base.split == "val").to_numpy(); b0, P0 = base[v].reset_index(drop=True), P[v]
    keep, M = merge_groups(b0, 16.0, "mix"); bm = b0.iloc[keep].reset_index(drop=True)
    rows = make_rows(bm, M @ P0, 8, 1.25, 100.0, 1.0, 8.0); rxy2 = to_geom(rows[["x", "y"]].to_numpy(float))
    d_pred = nn_dist(gimg, gxy, b0.image_filename.to_numpy(), b0[["x", "y"]].to_numpy(float)); d_merge = nn_dist(gimg, gxy, bm.image_filename.to_numpy(), bm[["x", "y"]].to_numpy(float))
    d_any = nn_dist(gimg, gxy, rows.image_filename.to_numpy(), rxy2); d_cls = np.full(len(ann), np.inf)
    for c in range(N):
        rc = rows["class"].to_numpy() == c; m = gc == c
        if m.any() and rc.any():
            d_cls[m] = nn_dist(gimg[m], gxy[m], rows.image_filename.to_numpy()[rc], rxy2[rc])
    t = pd.DataFrame({"detector@15": per_class(lambda m: np.mean(d_pred[m] <= 15), gc, ""), "sau_gop16@15": per_class(lambda m: np.mean(d_merge[m] <= 15), gc, ""),
                      "dong_nop_bat_ky@15": per_class(lambda m: np.mean(d_any[m] <= 15), gc, ""), "dong_nop_DUNG_LOP@15": per_class(lambda m: np.mean(d_cls[m] <= 15), gc, ""),
                      "dong_nop_DUNG_LOP@33": per_class(lambda m: np.mean(d_cls[m] <= 33.3), gc, "")})
    print(f"\n[A5] recall qua pipeline v6 ({a.v6}): {len(b0) / b0.image_filename.nunique():.0f} -> gộp 16 px {len(bm) / bm.image_filename.nunique():.0f} nút / ảnh -> "
          f"{len(rows) / rows.image_filename.nunique():.0f} dòng nộp / ảnh:\n" + t.round(3).to_string(), flush=True)
    cb = pd.cut(crowd, [-1, 0, 1, 3, 100], labels=["0", "1", "2-3", ">=4"])
    t = pd.DataFrame(dict(n=pd.Series(cb).value_counts().sort_index(), recall15=pd.Series(d <= 15).groupby(cb).mean(), dung_lop15=pd.Series(d_cls <= 15).groupby(cb).mean()))
    print("\n[A6a] theo số GT khác trong 40 px:\n" + t.round(3).to_string(), flush=True)
    sl = pd.Series(gimg).map(slide_of); t = pd.DataFrame(dict(n=sl.value_counts(), recall15=pd.Series(d <= 15).groupby(sl).mean(), dung_lop15=pd.Series(d_cls <= 15).groupby(sl).mean()))
    print("\n[A6b] theo slide:\n" + t.sort_values("recall15").round(3).to_string(), flush=True)
    # ===================== B. PHÂN LOẠI
    print("\n== B. PHÂN LOẠI trên detection đã ghép GT (val)", flush=True)
    res = {}
    for nm, pred in (("v5", a.v5), ("v6", a.v6)):
        bb, PP = load_probs([pred]); v = (bb.split == "val").to_numpy(); bb, PP = bb[v].reset_index(drop=True), PP[v]; y = bb.y_label.to_numpy().astype(int); m = y >= 0
        for tau in (0.0, 1.0):
            res[(nm, tau)] = (y[m], adjust(PP, tau, 0.0, None, class_prior())[m], bb.image_filename.to_numpy()[m])
    rows = []
    for (nm, tau), (y, Pm, _) in res.items():
        am = Pm.argmax(1); srt = np.argsort(-Pm, 1)
        for c in range(N):
            tp = np.sum((am == c) & (y == c)); prec = tp / max((am == c).sum(), 1); rec = tp / max((y == c).sum(), 1)
            rows.append(dict(model=f"{nm} τ={tau:g}", lop=CLASSES[c], n=int((y == c).sum()), precision=prec, recall=rec, F1=2 * prec * rec / max(prec + rec, 1e-9),
                             top2=np.mean((srt[y == c, :2] == c).any(1)), top3=np.mean((srt[y == c, :3] == c).any(1)),
                             AUC=roc_auc_score(y == c, Pm[:, c]) if 0 < (y == c).sum() < len(y) else np.nan))
        rows.append(dict(model=f"{nm} τ={tau:g}", lop="acc / macro-F1", n=len(y), precision=np.mean(am == y), recall=np.nan,
                         F1=np.mean([r["F1"] for r in rows[-N:]]), top2=np.mean((srt[:, :2] == y[:, None]).any(1)), top3=np.mean((srt[:, :3] == y[:, None]).any(1)), AUC=np.nan))
    B1 = pd.DataFrame(rows)
    for key in ("F1", "recall", "precision", "top3", "AUC"):
        print(f"\n[B1] {key} theo lớp (cột = model):\n" + B1.pivot(index="lop", columns="model", values=key).reindex(CLASSES + ["acc / macro-F1"]).round(3).to_string(), flush=True)
    y, Pm, im = res[("v6", 0.0)]; cm = pd.crosstab(pd.Series([CLASSES[i] for i in y], name="GT"), pd.Series([CLASSES[i] for i in Pm.argmax(1)], name="dự đoán")).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    print("\n[B2] ma trận nhầm lẫn v6 τ=0 (% theo hàng GT; cột cuối = số tế bào):\n" + (cm.div(cm.sum(1).clip(lower=1), axis=0) * 100).round(0).astype(int).assign(n=cm.sum(1)).to_string(), flush=True)
    rows = []
    for pa, pb in PAIRS:
        ia, ib = C[pa], C[pb]; r = dict(cap=f"{pb} vs {pa}")
        for nm in ("v5", "v6"):
            y, Pm, _ = res[(nm, 0.0)]; s = (y == ia) | (y == ib)
            r[nm] = roc_auc_score(y[s] == ib, Pm[s, ib] / (Pm[s, ia] + Pm[s, ib] + 1e-12)) if min((y == ia).sum(), (y == ib).sum()) >= 3 else np.nan
        r["n"] = f"{(res[('v6', 0.0)][0] == ia).sum()}/{(res[('v6', 0.0)][0] == ib).sum()}"; rows.append(r)
    t = pd.DataFrame(rows).set_index("cap"); t["Δ"] = t.v6 - t.v5; print("\n[B3] AUC từng cặp (0.5 = ngẫu nhiên):\n" + t.round(3).to_string(), flush=True)
    gid = np.zeros(N, int)
    for k, (g, cs) in enumerate(GROUPS.items()):
        gid[[C[c] for c in cs]] = k
    rows = []
    for (nm, tau), (y, Pm, _) in res.items():
        Pg = np.stack([Pm[:, [C[c] for c in cs]].sum(1) for cs in GROUPS.values()], 1); yg = gid[y]; r = dict(model=f"{nm} τ={tau:g}", tang1_acc=np.mean(Pg.argmax(1) == yg))
        for k, (g, cs) in enumerate(GROUPS.items()):
            m = yg == k; r[f"tang1_recall_{g}"] = np.mean(Pg[m].argmax(1) == k)
            if len(cs) > 1:
                ii = [C[c] for c in cs]; r[f"tang2_{g}"] = np.mean(np.array(ii)[Pm[m][:, ii].argmax(1)] == y[m])
        rows.append(r)
    print("\n[B4] theo TẦNG CÂY (tầng 2 = đúng lá khi đã biết đúng nhóm):\n" + pd.DataFrame(rows).set_index("model").round(3).to_string(), flush=True)
    (y5, P5, im5), (y6, P6, im6) = res[("v5", 0.0)], res[("v6", 0.0)]; s5, s6 = pd.Series(im5).map(slide_of), pd.Series(im6).map(slide_of)
    t = pd.DataFrame(dict(n=s6.value_counts(), acc_v5=pd.Series(P5.argmax(1) == y5).groupby(s5).mean(), acc_v6=pd.Series(P6.argmax(1) == y6).groupby(s6).mean())); t["Δ"] = t.acc_v6 - t.acc_v5
    print("\n[B5] acc theo slide (τ=0):\n" + t.sort_values("Δ").round(3).to_string(), flush=True)
    d = OUT / "t115_report"; d.mkdir(parents=True, exist_ok=True); B1.to_csv(d / "classification.csv", index=False, float_format="%.4f"); print("->", d, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", default="rtdetr_x_nbs16"); ap.add_argument("--v5", default="MS_bg"); ap.add_argument("--v6", default="MS_bg_t90_flat_allR_cw0")
    main(ap.parse_args())
