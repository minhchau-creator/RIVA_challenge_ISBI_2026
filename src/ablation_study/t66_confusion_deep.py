"""PHÂN TÍCH SÂU CONFUSION MATRIX của một hệ thống (mặc định v5 = stage4/pred_MS_bg.csv) trên val: các cặp nhầm có bị lệch về
SỐ MẪU, HÌNH DẠNG (nhân CellposeSAM + ảnh), hay PHÂN BỐ ĐẦU RA không -> cơ sở để thiết kế "độ tin cậy theo cặp".
Tế bào phân tích = detection (không phải GT thêm vào) đã ghép GT (y_label >= 0, Hungarian 15 px của t18); dự đoán = argmax 8 lớp.

Bảng (<RIVA3_OUT>/t66_confusion/<--name>_*.csv):
  counts     mỗi lớp: số GT train / val, số slide, số ảnh; tỉ lệ train/val; slide chiếm nhiều nhất (độ tập trung)
  pairs      mỗi cặp (thật a -> đoán b) có >= --min_n tế bào: số lỗi, % hàng, số slide góp lỗi, slide góp nhiều nhất (%),
             % lỗi nằm trong ảnh mà tên ảnh (= chẩn đoán slide) chứa b, so với % tế bào a đúng nằm trong ảnh như vậy (thiên lệch NGỮ CẢNH SLIDE)
  shape      mỗi cặp x đặc trưng: trung vị ở 3 nhóm (a đúng | a->b | b đúng) + AUC tách a với b bằng riêng đặc trưng đó (trên tế bào GT,
             dùng cả train để đủ mẫu) + AUC tách a->b với a đúng (lỗi có "trông khác" a đúng không)
             đặc trưng: diện tích / độ tròn / độ đặc / độ lệch tâm nhân, độ tối nhân (xám trong mask), độ tối nền 64 px, mật độ
             detection trong 100 px, det_score, khoảng cách tới mép ảnh, có mask hay không
  output     mỗi cặp: trung vị p(a), p(b), lề p(b) - p(a), entropy, p_tế_bào (plab), % lớp thật nằm trong top-2 / top-3
  calib      mỗi lớp dự đoán: độ tin cậy trung bình vs độ chính xác (ECE 10 bin), AUROC của lề top1 - top2 để phát hiện lỗi
  pairconf   AUROC "mô hình có tự biết mình đang nhầm cặp này không": điểm = p(b) / (p(a) + p(b)) trên tế bào thật a hoặc b
  probe      hồi quy logistic theo slide (GroupKFold) tách a / b: chỉ [logit a - logit b] vs + hình thái + độ tối -> thông tin hình dạng
             có bổ sung cho mô hình không (cổng quyết định cho nhánh mask / ảnh xám của t67)
Chạy:  python src/ablation_study/t66_confusion_deep.py --preds MS_bg --name v5_bg
Thử nhỏ:  RIVA3_WORK=data/preprocessed_data/p3_smoke ... --preds SMOKE_bg --name smoke --min_n 1
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, CLASSES, S, load_annotations, load_image, load_mask, slide_of, to_geom   # noqa: E402
from features import morph_raw                                                                        # noqa: E402

N = len(CLASSES)
FEATS = ["nuc_area", "nuc_circularity", "nuc_solidity", "nuc_eccentricity", "nuc_dark", "bg_dark64", "density100",
         "det_score", "edge_dist", "has_mask"]


def auc(pos, neg):
    """AUC Mann-Whitney (0.5 = không tách được); nan nếu thiếu mẫu."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) < 3 or len(neg) < 3:
        return np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def cell_features(df, nuc):
    """df: image_filename, x, y (toạ độ hình học) [+ det_score] -> DataFrame đặc trưng hình dạng, cùng thứ tự."""
    out = pd.DataFrame(index=df.index, columns=FEATS, dtype=float)
    by_nuc = dict(tuple(nuc.groupby("image_filename")))
    for f, g in df.groupby("image_filename"):
        xy = g[["x", "y"]].to_numpy()
        m = load_mask(f)
        img = load_image(f)
        gray = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.float32)
        ni = by_nuc.get(f)
        raw, has = morph_raw(xy, m, ni) if (m is not None and ni is not None) else (np.zeros((len(g), 6)), np.zeros(len(g), bool))
        out.loc[g.index, "nuc_area"] = np.where(has, np.exp(raw[:, 0]), np.nan)
        out.loc[g.index, "nuc_circularity"] = np.where(has, raw[:, 1], np.nan)
        out.loc[g.index, "nuc_solidity"] = np.where(has, raw[:, 2], np.nan)
        out.loc[g.index, "nuc_eccentricity"] = np.where(has, raw[:, 3], np.nan)
        out.loc[g.index, "has_mask"] = has.astype(float)
        ix = np.clip(np.floor(xy[:, 0]).astype(int), 0, S - 1); iy = np.clip(np.floor(xy[:, 1]).astype(int), 0, S - 1)
        if m is not None:
            ids = m[iy, ix]
            dark = np.full(len(g), np.nan)
            u = np.unique(ids[ids > 0])
            if len(u):
                mean = dict(zip(u, ndimage.mean(gray, labels=m, index=u)))
                dark = np.array([255.0 - mean[i] if i > 0 else np.nan for i in ids])
            out.loc[g.index, "nuc_dark"] = dark
        ii = ndimage.uniform_filter(gray, 64)                              # độ tối trung bình ô 64 px quanh tâm
        out.loc[g.index, "bg_dark64"] = 255.0 - ii[iy, ix]
        out.loc[g.index, "edge_dist"] = np.minimum.reduce([xy[:, 0], xy[:, 1], S - xy[:, 0], S - xy[:, 1]])
        if "det_score" in g:
            out.loc[g.index, "det_score"] = g.det_score.to_numpy()
    return out


def density(df, allnodes, r=100.0, min_det=0.3):
    d = np.zeros(len(df))
    by = {f: g[["x", "y"]].to_numpy() for f, g in allnodes[allnodes.det_score >= min_det].groupby("image_filename")}
    pos = {f: i for f, i in df.groupby("image_filename").indices.items()}
    for f, idx in pos.items():
        if f in by:
            t = cKDTree(by[f])
            d[idx] = [len(n) - 1 for n in t.query_ball_point(df[["x", "y"]].to_numpy()[idx], r)]
    return d


def ece(conf, correct, bins=10):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return e


def probe(Xb, Xf, y, groups):
    """AUC OOF (GroupKFold theo slide) của logistic regression với đặc trưng cơ sở Xb và Xb + Xf."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    ng = len(np.unique(groups))
    if ng < 3 or min((y == 0).sum(), (y == 1).sum()) < 5:
        return np.nan, np.nan
    res = []
    for X in (Xb, np.concatenate([Xb, Xf], 1)):
        p = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=min(5, ng)).split(X, y, groups):
            if len(np.unique(y[tr])) < 2:
                p[te] = 0.5; continue
            clf = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
            p[te] = clf.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        res.append(auc(p[y == 1], p[y == 0]))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="MS_bg", help="tên stage4/pred_<tên>.csv"); ap.add_argument("--name", default="v5_bg")
    ap.add_argument("--min_n", type=int, default=15, help="cặp (a -> b) có ít nhất min_n tế bào mới phân tích")
    ap.add_argument("--train_ref", type=int, default=3000, help="số tế bào GT train tối đa mỗi lớp dùng làm tham chiếu hình dạng (0 = bỏ)")
    a = ap.parse_args()
    d = OUT / "t66_confusion"; d.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)

    pr = pd.read_csv(WORK / "stage4" / f"pred_{a.preds}.csv")
    allnodes = pr.copy()
    v = pr[(pr.split == "val") & (~pr.source_gt.astype(bool)) & (pr.y_label >= 0)].reset_index(drop=True)
    L = v[[f"logit_{c}" for c in range(N)]].to_numpy()
    P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    y, yp = v.y_label.to_numpy().astype(int), P.argmax(1)
    v["slide"] = v.image_filename.map(slide_of)
    v["dx"] = v.image_filename.str.split("_").str[0]                      # chẩn đoán slide ghi trong tên ảnh (HSIL_LSIL_.. -> phần đầu)
    print(f"== {a.name}: {len(v)} tế bào val đã ghép GT, {v.image_filename.nunique()} ảnh, {v.slide.nunique()} slide | acc {np.mean(y == yp):.3f}")

    # ---------- 1. số mẫu ----------
    ann = load_annotations()
    ann["slide"] = ann.image_filename.map(slide_of)
    rows = []
    for c, name in enumerate(CLASSES):
        r = dict(cls=name)
        for sp in ("train", "val"):
            g = ann[(ann.split == sp) & (ann["class"] == c)]
            r[f"n_{sp}"] = len(g); r[f"slides_{sp}"] = g.slide.nunique(); r[f"images_{sp}"] = g.image_filename.nunique()
            r[f"top_slide_share_{sp}"] = float(g.slide.value_counts(normalize=True).iloc[0]) if len(g) else np.nan
        r["train_frac"] = r["n_train"] / max(1, (ann.split == "train").sum())
        r["val_frac"] = r["n_val"] / max(1, (ann.split == "val").sum())
        r["pred_frac_val"] = float(np.mean(yp == c)); r["true_frac_val_matched"] = float(np.mean(y == c))
        rows.append(r)
    counts = pd.DataFrame(rows); counts.to_csv(d / f"{a.name}_counts.csv", index=False, float_format="%.4f")
    print("\n[1] SỐ MẪU (n, số slide, slide lớn nhất chiếm bao nhiêu %, tỉ lệ đoán vs tỉ lệ thật trên val)"); print(counts.round(3).to_string(index=False))

    # ---------- 2. các cặp nhầm + ngữ cảnh slide ----------
    pairs = []
    for ai in range(N):
        for bi in range(N):
            if ai == bi:
                continue
            e = (y == ai) & (yp == bi)
            if e.sum() < a.min_n:
                continue
            ok = (y == ai) & (yp == ai)
            in_b = v.image_filename.str.contains(CLASSES[bi]).to_numpy()
            sl = v.slide[e].value_counts()
            pairs.append(dict(pair=f"{CLASSES[ai]}->{CLASSES[bi]}", a=ai, b=bi, n_err=int(e.sum()), row_pct=float(e.sum() / max(1, (y == ai).sum())),
                              n_slides_err=int(sl.size), top_slide=sl.index[0], top_slide_pct=float(sl.iloc[0] / e.sum()),
                              err_in_b_images=float(in_b[e].mean()), ok_in_b_images=float(in_b[ok].mean()) if ok.any() else np.nan))
    pairs = pd.DataFrame(pairs).sort_values("n_err", ascending=False)
    pairs.to_csv(d / f"{a.name}_pairs.csv", index=False, float_format="%.4f")
    print("\n[2] CẶP NHẦM (err_in_b_images >> ok_in_b_images = lỗi dồn vào ảnh của slide chẩn đoán b -> mô hình dựa vào ngữ cảnh slide)")
    print(pairs.drop(columns=["a", "b"]).round(3).to_string(index=False))

    # ---------- 3. hình dạng ----------
    print("\n[3] tính đặc trưng hình dạng (mask CellposeSAM + ảnh) ...", flush=True)
    nuc = pd.read_csv(WORK / "nuclei.csv")
    F = cell_features(v, nuc); F["density100"] = density(v, allnodes)
    ref = None
    if a.train_ref:                                                        # tham chiếu GT train (đủ mẫu cho lớp hiếm)
        tr = ann[ann.split == "train"].copy()
        tr = pd.concat([g.sample(min(len(g), a.train_ref), random_state=0) for _, g in tr.groupby("class")]).reset_index(drop=True)
        xy = to_geom(tr[["x", "y"]].to_numpy()); tr["x"], tr["y"] = xy[:, 0], xy[:, 1]
        ref = cell_features(tr[["image_filename", "x", "y"]], nuc); ref["cls"] = tr["class"].to_numpy()
    shape = []
    for _, p in pairs.iterrows():
        ai, bi = p.a, p.b
        A_ok, E, B_ok = (y == ai) & (yp == ai), (y == ai) & (yp == bi), (y == bi) & (yp == bi)
        for f in FEATS:
            col = F[f].to_numpy(float)
            r = dict(pair=p.pair, feat=f, med_a_ok=np.nanmedian(col[A_ok]) if A_ok.any() else np.nan, med_err=np.nanmedian(col[E]),
                     med_b_ok=np.nanmedian(col[B_ok]) if B_ok.any() else np.nan, auc_err_vs_a_ok=auc(col[E], col[A_ok]),
                     auc_a_vs_b_val=auc(col[y == ai], col[y == bi]))
            if ref is not None and f in ref:
                rc = ref[f].to_numpy(float)
                r["auc_a_vs_b_train"] = auc(rc[ref.cls == ai], rc[ref.cls == bi])
            shape.append(r)
    shape = pd.DataFrame(shape); shape.to_csv(d / f"{a.name}_shape.csv", index=False, float_format="%.4f")
    print("[3] HÌNH DẠNG: đặc trưng có |AUC - 0.5| >= 0.1 (tách được a / b, hoặc lỗi trông khác a đúng)")
    sig = shape[(shape.auc_a_vs_b_val.sub(0.5).abs() >= 0.1) | (shape.auc_err_vs_a_ok.sub(0.5).abs() >= 0.1)
                | (shape.get("auc_a_vs_b_train", pd.Series(0.5, index=shape.index)).sub(0.5).abs() >= 0.1)]
    print(sig.round(3).to_string(index=False))

    # ---------- 4. phân bố đầu ra ----------
    ent = -(P * np.log(P + 1e-12)).sum(1)
    rank = (-P).argsort(1).argsort(1)                                     # hạng của từng lớp (0 = top-1)
    out = []
    for _, p in pairs.iterrows():
        ai, bi = p.a, p.b
        for tag, m in (("a_ok", (y == ai) & (yp == ai)), ("a->b", (y == ai) & (yp == bi)), ("b_ok", (y == bi) & (yp == bi))):
            if not m.any():
                continue
            out.append(dict(pair=p.pair, group=tag, n=int(m.sum()), p_a=np.median(P[m, ai]), p_b=np.median(P[m, bi]),
                            margin_b_minus_a=np.median(P[m, bi] - P[m, ai]), entropy=np.median(ent[m]), plab=np.median(v.plab.to_numpy()[m]),
                            true_in_top2=float(np.mean(rank[m, y[m]] <= 1)), true_in_top3=float(np.mean(rank[m, y[m]] <= 2))))
    out = pd.DataFrame(out); out.to_csv(d / f"{a.name}_output.csv", index=False, float_format="%.4f")
    print("\n[4] PHÂN BỐ ĐẦU RA (trung vị; true_in_top2 cao = lỗi argmax nhưng mAP top-8 vẫn còn điểm)"); print(out.round(3).to_string(index=False))

    # ---------- 5. hiệu chỉnh + khả năng tự biết nhầm ----------
    s = np.sort(P, 1)
    marg, conf, correct = s[:, -1] - s[:, -2], s[:, -1], (y == yp).astype(float)
    cal = [dict(pred_cls="ALL", n=len(v), mean_conf=conf.mean(), accuracy=correct.mean(), ece=ece(conf, correct),
                auroc_margin_detects_error=auc(-marg[correct == 0], -marg[correct == 1]))]
    for c in range(N):
        m = yp == c
        if m.sum() >= 5:
            cal.append(dict(pred_cls=CLASSES[c], n=int(m.sum()), mean_conf=conf[m].mean(), accuracy=correct[m].mean(), ece=ece(conf[m], correct[m]),
                            auroc_margin_detects_error=auc(-marg[m & (correct == 0)], -marg[m & (correct == 1)])))
    cal = pd.DataFrame(cal); cal.to_csv(d / f"{a.name}_calib.csv", index=False, float_format="%.4f")
    print("\n[5] HIỆU CHỈNH (mean_conf > accuracy = tự tin quá mức; AUROC lề top1-top2 phát hiện lỗi)"); print(cal.round(3).to_string(index=False))

    pc = []
    for _, p in pairs.iterrows():
        ai, bi = p.a, p.b
        m = (y == ai) | (y == bi)
        sc = P[m, bi] / (P[m, ai] + P[m, bi] + 1e-12)
        pc.append(dict(pair=p.pair, n_a=int((y == ai).sum()), n_b=int((y == bi).sum()), auroc_pair=auc(sc[y[m] == bi], sc[y[m] == ai])))
    pc = pd.DataFrame(pc); pc.to_csv(d / f"{a.name}_pairconf.csv", index=False, float_format="%.4f")
    print("\n[6] TỰ BIẾT NHẦM CẶP: AUROC của p(b)/(p(a)+p(b)) tách thật-b với thật-a (1 = tách hoàn hảo)"); print(pc.round(3).to_string(index=False))

    # ---------- 6. probe: hình dạng có bổ sung cho mô hình không ----------
    pb = []
    shape_cols = ["nuc_area", "nuc_circularity", "nuc_solidity", "nuc_eccentricity", "nuc_dark", "bg_dark64", "density100"]
    for _, p in pairs.iterrows():
        ai, bi = p.a, p.b
        m = (y == ai) | (y == bi)
        Xb = (L[m, bi] - L[m, ai])[:, None]
        Xf = F.loc[m, shape_cols].to_numpy(float)
        r0, r1 = probe(Xb, Xf, (y[m] == bi).astype(int), v.slide.to_numpy()[m])
        pb.append(dict(pair=p.pair, auc_logit_only=r0, auc_logit_plus_shape=r1, gain=r1 - r0 if np.isfinite(r0) and np.isfinite(r1) else np.nan))
    pb = pd.DataFrame(pb); pb.to_csv(d / f"{a.name}_probe.csv", index=False, float_format="%.4f")
    print("\n[7] PROBE theo slide (val): thêm hình dạng vào logit có tách a / b tốt hơn không (gain > 0.02 = đáng làm nhánh mask / xám)")
    print(pb.round(3).to_string(index=False))
    print("->", d)
