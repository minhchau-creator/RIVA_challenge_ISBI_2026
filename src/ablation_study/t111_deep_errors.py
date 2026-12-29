"""T111 · PHÂN TÍCH LỖI SÂU CHO v6 (CPU, chỉ phân tích). Mở rộng t77 (vốn chạy trên v5):
[A] mAP, mAP50, mAP75 thật và với tâm hoàn hảo -> phần mất do VỊ TRÍ ở ngưỡng IoU cao.
[B] ORACLE RIÊNG trên v6: cls (phân loại hoàn hảo) · junk_non (xoá detection rác KHÔNG có nhân CellposeSAM trong 12 px) ·
    junk_nuc (xoá detection rác CÓ nhân = tế bào thật không được gán nhãn) · dup (bản trùng <= 33 px) · rank · center · recall.
[C] AP TỪNG LỚP dưới mỗi oracle + oracle cls_c (CHỈ sửa phân loại cho tế bào GT lớp c) -> lớp nào mất vì đâu.
[D] PHÂN LOẠI FP KIỂU TIDE: trong n_GT(c) dòng conf cao nhất của lớp c (đúng vùng quyết định AP): đúng / sai lớp (GT thật là gì) / trùng /
    rác có nhân / rác không nhân.
[E] LỆCH PHÂN BỐ val vs FINAL (không có GT final): số nút / ảnh, tỉ lệ argmax từng lớp (τ = 0), tỉ lệ nút có nhân, điểm det trung vị.
Chạy:  python -u src/ablation_study/t111_deep_errors.py [--preds MS_bg_t90_flat_allR_cw0]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, ANN_DIR, CLASSES, to_geom, to_label, images_of   # noqa: E402
from t51_submit import load_probs, adjust, class_prior, merge_groups, make_rows, official_map   # noqa: E402

N = len(CLASSES)


def rows_of(b, P, a):
    if a.merge_px:
        keep, M = merge_groups(b, a.merge_px, "mix"); b, P = b.iloc[keep].reset_index(drop=True), M @ P
    return make_rows(b, P, a.topk, a.alpha, 100.0, a.gamma, a.dedup)


def score(b, P, a, gts, per_class=False, full=False):
    df = rows_of(b, P, a); r = official_map(df, gts)
    if not per_class:
        return r if full else r["map"]
    ap = {CLASSES[c]: (official_map(df[df["class"] == c], gts[gts["class"] == c])["map"] if (gts["class"] == c).any() else np.nan) for c in range(N)}
    return r["map"], ap


def has_nucleus(img_names, xy_geom, nuc, r=12.0):
    out = np.zeros(len(xy_geom), bool)
    for f, idx in pd.Series(np.arange(len(img_names))).groupby(np.asarray(img_names)).indices.items():
        t = nuc.get(f)
        if t is not None and len(t):
            out[idx] = cKDTree(t).query(xy_geom[idx])[0] <= r
    return out


def main(a):
    base, P = load_probs([a.preds]); P = adjust(P, a.la_tau, 0.0, None, class_prior())
    nucdf = pd.read_csv(WORK / "nuclei.csv", usecols=["image_filename", "cx", "cy"]); nuc = {f: g[["cx", "cy"]].to_numpy(float) for f, g in nucdf.groupby("image_filename")}
    v = (base.split == "val").to_numpy(); b0, P0 = base[v].reset_index(drop=True), P[v]
    ann = pd.read_csv(ANN_DIR / "val.csv"); ann = ann[ann.image_filename.isin(set(b0.image_filename))].reset_index(drop=True)
    gts = ann[["image_filename", "x", "y", "width", "height", "class"]]; gxy = to_geom(ann[["x", "y"]].to_numpy()); gcls = ann["class"].to_numpy().astype(int)
    near, gidx = np.full(len(b0), np.inf), np.full(len(b0), -1)
    by = {f: np.flatnonzero(ann.image_filename.to_numpy() == f) for f in ann.image_filename.unique()}
    for f, idx in b0.groupby("image_filename").indices.items():
        if f in by:
            d, j = cKDTree(gxy[by[f]]).query(b0[["x", "y"]].to_numpy()[idx]); near[idx], gidx[idx] = d, by[f][j]
    y = b0.y_label.to_numpy().astype(int); matched = y >= 0; junk, dup = near > 33, (~matched) & (near <= 33)
    hn = has_nucleus(b0.image_filename.to_numpy(), b0[["x", "y"]].to_numpy(float), nuc); jn, jx = junk & hn, junk & ~hn
    hit = np.zeros(len(ann), bool); hit[gidx[matched]] = True; miss = np.flatnonzero(~hit)
    print(f"[t111] {a.preds} | val: {len(b0)} detection | ghép GT {matched.sum()} | rác {junk.sum()} (có nhân {jn.sum()}, KHÔNG nhân {jx.sum()}) | trùng {dup.sum()} | GT {len(ann)}, sót ~{len(miss)}", flush=True)

    def apply(ops, cls_only=None):
        b, Pm = b0.copy(), P0.copy(); keep = np.ones(len(b), bool)
        if "cls" in ops:
            sel = matched if cls_only is None else matched & (y == cls_only); Pm[sel] = np.eye(N)[y[sel]]
        if "rank" in ops:
            b.loc[matched, "det_score"] = 1.0; b.loc[matched, "plab"] = 1.0
        if "center" in ops:
            b.loc[matched, "x"] = gxy[gidx[matched], 0]; b.loc[matched, "y"] = gxy[gidx[matched], 1]
        for op, m in (("junk_non", jx), ("junk_nuc", jn), ("dup", dup)):
            if op in ops:
                keep &= ~m
        b, Pm = b[keep].reset_index(drop=True), Pm[keep]
        if "recall" in ops and len(miss):
            add = pd.DataFrame(dict(image_filename=ann.image_filename.to_numpy()[miss], x=gxy[miss, 0], y=gxy[miss, 1], det_score=float(np.median(b0.det_score[matched])), plab=1.0))
            b = pd.concat([b, add], ignore_index=True); Pm = np.vstack([Pm, np.eye(N)[gcls[miss]]])
        return b, Pm

    # [A]
    r = score(b0, P0, a, gts, full=True); rc = score(*apply({"center"}), a, gts, full=True)
    print(f"\n== [A] v6 thật: mAP {r['map']:.4f} | mAP50 {r['map_50']:.4f} | mAP75 {r['map_75']:.4f}  ||  tâm hoàn hảo: {rc['map']:.4f} | {rc['map_50']:.4f} | {rc['map_75']:.4f}", flush=True)
    # [B]
    OPS = ("cls", "junk_non", "junk_nuc", "dup", "rank", "center", "recall"); real, ap_real = score(b0, P0, a, gts, True)
    print("\n== [B] ORACLE RIÊNG (sửa hoàn hảo 1 nguồn lỗi):", flush=True); res = {}
    for op in OPS:
        m, ap = score(*apply({op}), a, gts, True); res[op] = ap; print(f"   {op:9s} -> {m:.4f} ({m - real:+.4f})", flush=True)
    # [C]
    T = pd.DataFrame({"n_GT": pd.Series(gcls).value_counts().reindex(range(N)).fillna(0).astype(int).to_numpy(), "AP": list(ap_real.values())}, index=CLASSES)
    for op in OPS:
        T[f"+{op}"] = np.array(list(res[op].values())) - T.AP
    T["+cls_own"] = [score(*apply({"cls"}, cls_only=c), a, gts, True)[1][CLASSES[c]] - T.AP.iloc[c] for c in range(N)]
    pd.set_option("display.width", 250)
    print("\n== [C] AP TỪNG LỚP và phần TĂNG nếu sửa hoàn hảo từng nguồn (+cls_own = chỉ sửa phân loại tế bào GT của chính lớp đó):\n" + T.round(4).to_string(), flush=True)
    # [D]
    df = rows_of(b0, P0, a); lab_g = ann[["x", "y"]].to_numpy(float); rows = []; conf_tab = {}
    for c in range(N):
        n = int((gcls == c).sum())
        if not n:
            continue
        top = df[df["class"] == c].sort_values("conf", ascending=False).head(n); cnt = dict(dung=0, sai_lop=0, trung=0, rac_co_nhan=0, rac_khong_nhan=0); claimed = set(); wrong = []
        for f, g in top.groupby("image_filename", sort=False):
            idx = by.get(f, np.array([], int)); xy = g[["x", "y"]].to_numpy(float)
            if len(idx):
                d, j = cKDTree(lab_g[idx]).query(xy); jj = idx[j]
            else:
                d, jj = np.full(len(g), np.inf), np.full(len(g), -1)
            hx = has_nucleus(np.full(len(g), f), to_geom(xy), nuc)
            for k in np.argsort(-g.conf.to_numpy()):
                if d[k] <= 33 and gcls[jj[k]] == c and jj[k] not in claimed:
                    cnt["dung"] += 1; claimed.add(jj[k])
                elif d[k] <= 33 and gcls[jj[k]] != c:
                    cnt["sai_lop"] += 1; wrong.append(CLASSES[gcls[jj[k]]])
                elif d[k] <= 33:
                    cnt["trung"] += 1
                else:
                    cnt["rac_co_nhan" if hx[k] else "rac_khong_nhan"] += 1
        tot = max(sum(cnt.values()), 1); w = pd.Series(wrong).value_counts()
        rows.append(dict(lop=CLASSES[c], n=n, **{k: v / tot for k, v in cnt.items()}, sai_thanh=", ".join(f"{i} {v}" for i, v in w.head(3).items())))
    print("\n== [D] TRONG n_GT DÒNG ĐIỂM CAO NHẤT CỦA MỖI LỚP (tỉ lệ):\n" + pd.DataFrame(rows).set_index("lop").round(3).to_string(), flush=True)
    # [E]
    P0raw = adjust(load_probs([a.preds])[1], 0.0, 0.0, None, class_prior())
    out = []
    for nm, imgs in (("val", set(b0.image_filename)), ("final", set(images_of("final")))):
        m = base.image_filename.isin(imgs).to_numpy()
        if not m.any():
            continue
        bb = base[m]; am = P0raw[m].argmax(1); hn2 = has_nucleus(bb.image_filename.to_numpy(), bb[["x", "y"]].to_numpy(float), nuc); hi = bb.det_score.to_numpy() > 0.3
        out.append(dict(tap=nm, anh=bb.image_filename.nunique(), nut_moi_anh=len(bb) / bb.image_filename.nunique(), det_tv=np.median(bb.det_score), co_nhan=hn2.mean(),
                        **{f"%{CLASSES[c]}": np.mean(am[hi] == c) for c in range(N)}))
    print("\n== [E] val vs FINAL (không GT): nút / ảnh, det trung vị, tỉ lệ có nhân, phân bố argmax τ=0 trên detection det > .3:\n" + pd.DataFrame(out).set_index("tap").round(3).to_string(), flush=True)
    d = OUT / "t111_deep_errors"; d.mkdir(parents=True, exist_ok=True); T.to_csv(d / f"{a.preds}_per_class.csv", float_format="%.4f"); pd.DataFrame(rows).to_csv(d / f"{a.preds}_tide.csv", index=False, float_format="%.4f")
    print("->", d, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--preds", default="MS_bg_t90_flat_allR_cw0"); ap.add_argument("--la_tau", type=float, default=1.0)
    ap.add_argument("--merge_px", type=float, default=16.0); ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=1.25); ap.add_argument("--gamma", type=float, default=1.0); ap.add_argument("--dedup", type=float, default=8.0)
    main(ap.parse_args())
