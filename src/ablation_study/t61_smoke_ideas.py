"""SMOKE TEST tiềm năng từng ý tưởng TRƯỚC khi train thật (rẻ, dùng lại dữ liệu đã có). Mọi đánh giá trên val.
density  mật độ tế bào / ảnh theo split (raw_<det>.csv); ảnh không thuộc train / val / test được gom vào 'khác (final?)'.
obj      ý tưởng p_obj (head "tế bào cần chấm", A3 / mẫu âm khó của ý tưởng 3): conf = det^α · p(lớp) · p_obj^γ trên hệ thống
         --preds (mặc định RT-DETR + LoRA). p_obj thử nghiệm = p(có nhãn) của tầng 3 có lớp 'không nhãn' (node_feats9 của v3,
         ĐÓNG BĂNG -> cận dưới của head train cùng LoRA). 2 ORACLE: (i) xoá detection NỀN THẬT (xa mọi GT > --far_px) = trần của p_obj;
         (ii) xoá mọi detection không khớp, kể cả BẢN TRÙNG gần GT = p_obj + gộp trùng hoàn hảo.
         --auc_sim: p_obj MÔ PHỎNG ở các mức AUC (nhãn = nền thật hay không; lỗi rải đều -> hơi lạc quan) -> head cần AUC bao nhiêu.
nms      gộp trùng KHÔNG PHÂN LỚP theo vị trí trước khi xuất top-k: bán kính --radii; 'giữ' = giữ xác suất của detection điểm cao nhất,
         'trộn' = trung bình xác suất lớp của cả cụm (trọng số det_score) để giữ các giả thuyết lớp của bản trùng.
         So mAP + AP từng lớp: nếu oracle tăng ít -> bỏ ý tưởng; nếu proxy đã tăng -> chắc chắn đáng làm.
hier     ý tưởng head phân cấp Bethesda (A4): logistic regression PHẲNG vs PHÂN CẤP trên cùng đặc trưng (probe_feats.npz của t60),
         OOF 5 fold: macro-F1, F1 từng lớp, top-3, tỉ lệ nhầm CÙNG NHÁNH vs KHÁC NHÁNH.
pos      trần của VỊ TRÍ và số lớp xuất / tế bào: dời tâm detection khớp GT (Hungarian 15 px) về phía tâm GT, còn lại --keep phần
         sai số (1 = gốc, 0 = tâm hoàn hảo), cho từng --ks (top-k lớp / tế bào). Cho biết khối mất do vị trí lớn đến đâu và top-8 có hơn top-3 không.
detrec   recall phát hiện theo lớp của 1 hoặc nhiều detector (raw_<det>.csv) trên val, ghép Hungarian ở bán kính 15 / 33 px
         (so detector có / không copy-paste: SCC, ENDO có được tìm thấy nhiều hơn không).
scale    ý tưởng đa tỉ lệ (A1): linear probe trên các tổ hợp crop (ngữ cảnh / + nhân / + tế bào): thêm crop nhân vào crop ngữ cảnh có tăng không.
(Đặc trưng ĐÓNG BĂNG -> chỉ là tín hiệu định hướng; LoRA train thật có thể tăng nhiều hơn.)

Chạy:  python src/ablation_study/t61_smoke_ideas.py density --det rtdetr_x_nbs16
       python src/ablation_study/t61_smoke_ideas.py obj --preds CN_s0 --lora --plab_nf node_feats9
       python src/ablation_study/t61_smoke_ideas.py pos --preds CN_s0 --lora
       python src/ablation_study/t61_smoke_ideas.py nms --preds CN_s0 --lora --ks 3 8
       python src/ablation_study/t61_smoke_ideas.py hier        (cần probe_feats.npz: chạy t60 probe trước)
       python src/ablation_study/t61_smoke_ideas.py scale
Kết quả: <RIVA3_OUT>/t61_smoke/*.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # module của pipeline 3
from config import WORK, OUT, ANN_DIR, CLASSES, N_FOLDS, images_of, to_geom
from t60_feature_importance import metrics, METRICS, RES as T60

N_CLS = len(CLASSES)
RES = OUT / "t61_smoke"


def show(t, name):
    RES.mkdir(parents=True, exist_ok=True)
    t.to_csv(RES / f"{name}.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(t.round(4).to_string(index=False))
    print("->", RES / f"{name}.csv")


# ---------------- mật độ ----------------
def run_density(a):
    d = pd.read_csv(WORK / f"raw_{a.det}.csv")
    split = {}
    for s in ("train", "val", "test", "final"):
        split.update({f: s for f in images_of(s)})
    d["split"] = d.image_filename.map(split).fillna("khác (final?)")
    rows = []
    for t in a.thr:
        n = d[d.score >= t].groupby(["split", "image_filename"]).size()
        for s, g in n.groupby(level=0):
            rows.append(dict(ngưỡng=t, split=s, số_ảnh=len(g), trung_vị=g.median(), p75=g.quantile(.75), p90=g.quantile(.9), max=g.max()))
    show(pd.DataFrame(rows), f"density_{a.det}")


# ---------------- p_obj ----------------
def run_obj(a):
    from t51_submit import load_probs, lora_mix, make_rows, official_map
    base, P = load_probs(a.preds)
    if a.lora:
        assert base.attrs.get("plora") is not None, "file pred không có cột plora_*"
        P = lora_mix(base, P, 1.0)
    v = (base.split == "val").to_numpy()
    b, P = base[v].reset_index(drop=True), P[v]
    pl = {}
    for p in sorted((WORK / a.plab_nf).glob("*.npz")):
        if p.name[:-4] in set(b.image_filename):
            z = np.load(p)
            pl.update(zip(z["node_id"].tolist(), z["plab"].mean(1).tolist()))
    proxy = b.node_id.map(pl).to_numpy(np.float64)
    assert np.isfinite(proxy).mean() > 0.99, f"{a.plab_nf}: chỉ khớp {np.isfinite(proxy).mean():.1%} nút (cần cùng nodes.csv)"
    proxy = np.nan_to_num(proxy, nan=1.0)
    if np.allclose(proxy, 1):
        raise SystemExit(f"{a.plab_nf} không có p(có nhãn) (tầng 3 không có lớp 'không nhãn')")
    gts = pd.read_csv(ANN_DIR / "val.csv")
    G = gts[gts.image_filename.isin(set(b.image_filename))][["image_filename", "x", "y", "width", "height", "class"]]
    hit = (b.y_label.to_numpy() >= 0).astype(np.float64)
    from scipy.spatial import cKDTree                                       # khoảng cách tới GT gần nhất (toạ độ hình học)
    near = np.full(len(b), np.inf)
    for f, idx in b.groupby("image_filename").indices.items():
        g = G[G.image_filename == f]
        if len(g):
            near[idx] = cKDTree(to_geom(g[["x", "y"]].to_numpy())).query(b[["x", "y"]].to_numpy()[idx])[0]
    far = np.maximum(hit, (near <= a.far_px).astype(np.float64))           # chỉ xoá detection NỀN THẬT (xa mọi GT > far_px), giữ bản trùng
    print(f"detection không khớp: {np.mean(hit == 0):.1%} | trong đó gần GT <= {a.far_px:g} px (bản trùng): {np.mean((hit == 0) & (near <= a.far_px)):.1%}")
    runs = [("gốc", np.ones(len(b)), 0.0)] + [(f"proxy γ={g}", proxy, g) for g in a.gamma] + \
           [(f"ORACLE nền thật (> {a.far_px:g} px)", far, 1.0), ("ORACLE nền + bản trùng", hit, 1.0)]
    from scipy.stats import norm
    rng = np.random.default_rng(0)
    for t in a.auc_sim:                                                      # p_obj mô phỏng: điểm Gauss cùng phương sai, AUC = Φ(μ/√2)
        z = rng.normal(size=len(b)) + np.sqrt(2) * norm.ppf(t) * far
        runs.append((f"MÔ PHỎNG AUC {t:.2f} (đo {auc(far, z):.3f})", 1 / (1 + np.exp(-z)), 1.0))
    rows = []
    for name, p, g in runs:
        bb = b.copy(); bb["plab"] = np.clip(p, 1e-6, 1)
        sub = make_rows(bb, P, a.topk, a.alpha, 100.0, g, a.dedup)
        r = dict(cấu_hình=name, **official_map(sub, G))
        for c in range(N_CLS):
            r[f"AP_{CLASSES[c]}"] = official_map(sub[sub["class"] == c], G[G["class"] == c])["map"]
        rows.append(r); print(f"  {name:20s} mAP {r['map']:.4f}")
    print(f"AUC proxy p(có nhãn) phân biệt detection khớp GT / không: {auc(hit, proxy):.3f}")
    show(pd.DataFrame(rows), f"obj_{'_'.join(a.preds)}")


def run_detrec(a):
    from t59_error_analysis import match
    gts = pd.read_csv(ANN_DIR / "val.csv")
    rows = []
    for det in a.dets:
        d = pd.read_csv(WORK / f"raw_{det}.csv")
        d = d[d.image_filename.isin(set(gts.image_filename)) & (d.score >= a.min_score)]
        by = dict(tuple(d.groupby("image_filename")))
        for r in a.radii_rec:
            hit = np.zeros(len(gts), bool)
            for f, idx in gts.groupby("image_filename").indices.items():
                if f in by:
                    _, dg, _ = match(by[f][["x", "y"]].to_numpy(), to_geom(gts[["x", "y"]].to_numpy()[idx]), r)
                    hit[idx] = dg >= 0
            row = dict(detector=det, bán_kính=r, số_det_mỗi_ảnh=len(d) / max(1, d.image_filename.nunique()), recall=hit.mean())
            row.update({f"R_{c}": hit[gts["class"].to_numpy() == i].mean() for i, c in enumerate(CLASSES)})
            row.update({f"sót_{c}": int((~hit[gts["class"].to_numpy() == i]).sum()) for i, c in enumerate(CLASSES) if c in ("SCC", "ENDO")})
            rows.append(row)
            print(f"  {det:22s} r={r:g}: recall {row['recall']:.4f} | SCC {row['R_SCC']:.3f} (sót {row['sót_SCC']}) | ENDO {row['R_ENDO']:.3f} (sót {row['sót_ENDO']})")
    show(pd.DataFrame(rows), "detrec")


def run_pos(a):
    from t51_submit import load_probs, lora_mix, make_rows, official_map
    from t59_error_analysis import match
    base, P = load_probs(a.preds)
    if a.lora:
        P = lora_mix(base, P, 1.0)
    v = (base.split == "val").to_numpy()
    b, P = base[v].reset_index(drop=True), P[v]
    gts = pd.read_csv(ANN_DIR / "val.csv")
    G = gts[gts.image_filename.isin(set(b.image_filename))][["image_filename", "x", "y", "width", "height", "class"]]
    det = b[["x", "y"]].to_numpy(np.float64); err = np.zeros_like(det)    # err = tâm GT - tâm detection (toạ độ hình học), 0 nếu không khớp
    for f, idx in b.groupby("image_filename").indices.items():
        g = G[G.image_filename == f]
        gd, _, _ = match(det[idx], to_geom(g[["x", "y"]].to_numpy()), a.radius)
        ok = gd >= 0
        err[idx[ok]] = to_geom(g[["x", "y"]].to_numpy())[gd[ok]] - det[idx[ok]]
    print(f"detection khớp GT: {np.mean(np.any(err != 0, 1)):.1%} | sai số tâm trung vị (đã khớp) {np.median(np.hypot(*err[np.any(err != 0, 1)].T)):.2f} px")
    rows = []
    for keep in a.keep:
        bb = b.copy(); bb[["x", "y"]] = det + (1 - keep) * err
        for k in a.ks:
            m = official_map(make_rows(bb, P, k, a.alpha, 100.0, 0.0, a.dedup), G)
            rows.append(dict(phần_sai_số_giữ=keep, top_k=k, **m)); print(f"  sai số x{keep:<4} top-{k}: mAP {m['map']:.4f} | mAP50 {m['map_50']:.4f}")
    show(pd.DataFrame(rows), f"pos_{'_'.join(a.preds)}")


def agnostic_merge(b, P, px, how):
    from scipy.spatial import cKDTree
    XY, sc = b[["x", "y"]].to_numpy(), b.det_score.to_numpy()
    keep, newP = [], []
    for _, idx in b.groupby("image_filename").indices.items():
        o = idx[np.argsort(-sc[idx], kind="stable")]
        tree = cKDTree(XY[o]); alive = np.ones(len(o), bool)
        for i in range(len(o)):
            if not alive[i]:
                continue
            nb = np.array([j for j in tree.query_ball_point(XY[o[i]], px) if alive[j]])
            alive[nb] = False; keep.append(o[i])
            w = sc[o[nb]] + 1e-9
            newP.append((P[o[nb]] * w[:, None]).sum(0) / w.sum() if how == "trộn" else P[o[i]])
    return b.iloc[keep].reset_index(drop=True), np.array(newP)


def run_nms(a):
    from t51_submit import load_probs, lora_mix, make_rows, official_map
    base, P = load_probs(a.preds)
    if a.lora:
        P = lora_mix(base, P, 1.0)
    v = (base.split == "val").to_numpy()
    b, P = base[v].reset_index(drop=True), P[v]
    gts = pd.read_csv(ANN_DIR / "val.csv")
    G = gts[gts.image_filename.isin(set(b.image_filename))][["image_filename", "x", "y", "width", "height", "class"]]
    rows = []
    for r in a.radii:
        for how in (["giữ"] if r == 0 else ["giữ", "trộn"]):
            bb, PP = (b, P) if r == 0 else agnostic_merge(b, P, r, how)
            for k in a.ks:
                m = official_map(make_rows(bb, PP, k, a.alpha, 100.0, 0.0, a.dedup), G)
                rows.append(dict(bán_kính=r, cách=how, top_k=k, số_detection=len(bb), **m))
                print(f"  r {r:4g} {how:4s} top-{k}: {len(bb):6d} detection | mAP {m['map']:.4f} | mAP50 {m['map_50']:.4f} | mAP75 {m['map_75']:.4f}")
    show(pd.DataFrame(rows), f"nms_{'_'.join(a.preds)}")


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.mean() < 1 else float("nan")


# ---------------- probe trên đặc trưng t60 ----------------
def load_probe():
    p = T60 / "probe_feats.npz"
    assert p.exists(), f"chưa có {p} (chạy: t60_feature_importance.py probe)"
    z = np.load(p, allow_pickle=True)
    return {k: z[k] for k in z.files if k not in ("label", "fold")}, z["label"], z["fold"]


def lr(C, it):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=it, class_weight="balanced"))


def oof_proba(X, y, fold, fit_predict):
    """OOF 5 fold trên các fold train (fold >= 0); trả xác suất (N, 8) (NaN ở hàng không đánh giá)."""
    P = np.full((len(y), N_CLS), np.nan)
    for f in range(N_FOLDS):
        te = fold == f
        if te.any():
            P[te] = fit_predict(X[(fold >= 0) & ~te], y[(fold >= 0) & ~te], X[te])
    return P


def summarize(name, y, P):
    m = metrics(y, P.argmax(1))
    top3 = np.mean([y[i] in np.argsort(-P[i])[:3] for i in range(len(y))])
    return dict(cấu_hình=name, **dict(zip(METRICS, m)), top3_acc=top3)


# cây Bethesda: nút 1 = {NILM, ENDO, INFL, BẤT THƯỜNG}; bất thường -> {mức thấp: ASCUS, LSIL} | {mức cao: HSIL, ASCH, SCC}
ID = {c: i for i, c in enumerate(CLASSES)}
L1 = {ID["NILM"]: 0, ID["ENDO"]: 1, ID["INFL"]: 2}                      # còn lại -> 3 (bất thường)
LOW, HIGH = [ID["ASCUS"], ID["LSIL"]], [ID["HSIL"], ID["ASCH"], ID["SCC"]]
BRANCH = {c: (L1[c] if c in L1 else (3 if c in LOW else 4)) for c in range(N_CLS)}   # nhánh để đo nhầm cùng nhánh


def hier_fit_predict(C, it):
    def fp(Xtr, ytr, Xte):
        y1 = np.array([L1.get(c, 3) for c in ytr])
        abn = y1 == 3
        m1 = lr(C, it).fit(Xtr, y1)
        m2 = lr(C, it).fit(Xtr[abn], np.isin(ytr[abn], HIGH).astype(int))                 # 0 = mức thấp, 1 = mức cao
        lo, hi = abn & np.isin(ytr, LOW), abn & np.isin(ytr, HIGH)
        m3l = lr(C, it).fit(Xtr[lo], ytr[lo]); m3h = lr(C, it).fit(Xtr[hi], ytr[hi])
        p1 = m1.predict_proba(Xte); p2 = m2.predict_proba(Xte)
        P = np.zeros((len(Xte), N_CLS))
        for c, j in L1.items():
            P[:, c] = p1[:, list(m1.classes_).index(j)]
        for m, w in ((m3l, p2[:, 0]), (m3h, p2[:, 1])):
            q = m.predict_proba(Xte)
            for k, c in enumerate(m.classes_):
                P[:, c] = p1[:, list(m1.classes_).index(3)] * w * q[:, k]
        return P
    return fp


def flat_fit_predict(C, it):
    def fp(Xtr, ytr, Xte):
        m = lr(C, it).fit(Xtr, ytr)
        P = np.zeros((len(Xte), N_CLS)); P[:, m.classes_] = m.predict_proba(Xte)
        return P
    return fp


def run_hier(a):
    feats, y, fold = load_probe()
    X = np.concatenate([feats[k] for k in a.groups], 1)
    tr = fold >= 0
    rows = []
    for name, fp in (("PHẲNG", flat_fit_predict(a.C, a.max_iter)), ("PHÂN CẤP", hier_fit_predict(a.C, a.max_iter))):
        P = oof_proba(X, y, fold, fp)[tr]
        r = summarize(name, y[tr], P)
        pred = P.argmax(1); wrong = pred != y[tr]
        same = np.array([BRANCH[p] == BRANCH[t] for p, t in zip(pred[wrong], y[tr][wrong])])
        r["nhầm_cùng_nhánh"] = same.mean(); r["nhầm_khác_nhánh"] = 1 - same.mean()
        rows.append(r); print(f"  {name:9s} macro-F1 {r['macro_f1']:.4f} | top-3 {r['top3_acc']:.4f}")
    show(pd.DataFrame(rows), "hier")


def run_scale(a):
    feats, y, fold = load_probe()
    tr = fold >= 0
    combos = [["ngữ cảnh"], ["tế bào"], ["nhân"], ["ngữ cảnh", "nhân"], ["ngữ cảnh", "tế bào"], ["ngữ cảnh", "nhân", "tế bào"]]
    rows = []
    for cb in combos:
        X = np.concatenate([feats[k] for k in cb], 1)
        r = summarize(" + ".join(cb), y[tr], oof_proba(X, y, fold, flat_fit_predict(a.C, a.max_iter))[tr])
        rows.append(r); print(f"  {r['cấu_hình']:28s} macro-F1 {r['macro_f1']:.4f}")
    show(pd.DataFrame(rows), "scale")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["density", "obj", "pos", "nms", "detrec", "hier", "scale"])
    ap.add_argument("--det", default="rtdetr_x_nbs16"); ap.add_argument("--thr", type=float, nargs="+", default=[0.3, 0.5])
    ap.add_argument("--preds", nargs="+", default=["CN_s0"]); ap.add_argument("--lora", action="store_true")
    ap.add_argument("--plab_nf", default="node_feats9", help="thư mục node_feats có p(có nhãn) (tầng 3 9 lớp)")
    ap.add_argument("--gamma", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--auc_sim", type=float, nargs="*", default=[], help="obj: các mức AUC mô phỏng, ví dụ 0.8 0.85 0.9 0.95")
    ap.add_argument("--radii", type=float, nargs="+", default=[0, 8, 12, 16, 20], help="nms: bán kính gộp trùng không phân lớp (px)")
    ap.add_argument("--far_px", type=float, default=33.0, help="obj: detection cách mọi GT hơn mức này = nền thật")
    ap.add_argument("--topk", type=int, default=3); ap.add_argument("--alpha", type=float, default=1.25); ap.add_argument("--dedup", type=float, default=8.0)
    ap.add_argument("--keep", type=float, nargs="+", default=[1.0, 0.5, 0.0], help="pos: phần sai số tâm giữ lại")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 8], help="pos: số lớp xuất / tế bào"); ap.add_argument("--radius", type=float, default=15.0)
    ap.add_argument("--dets", nargs="+", default=["rtdetr_x_nbs16"], help="detrec: tên raw_<det>.csv")
    ap.add_argument("--radii_rec", type=float, nargs="+", default=[15.0, 33.0]); ap.add_argument("--min_score", type=float, default=0.0)
    ap.add_argument("--groups", nargs="+", default=["ngữ cảnh", "nhân", "tế bào"], help="hier: nhóm đặc trưng probe dùng")
    ap.add_argument("--C", type=float, default=0.1); ap.add_argument("--max_iter", type=int, default=2000)
    a = ap.parse_args()
    dict(density=run_density, obj=run_obj, pos=run_pos, nms=run_nms, detrec=run_detrec, hier=run_hier, scale=run_scale)[a.mode](a)
