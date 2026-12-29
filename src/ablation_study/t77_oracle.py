"""PHÂN RÃ mAP CỦA HỆ THỐNG HIỆN TẠI (v5 + τ = 1, gộp 16 px, top-8, γ = 1) trên val: điểm mất ở đâu?
Mỗi ORACLE "sửa hoàn hảo" một nguồn lỗi rồi chấm lại bằng bộ chấm chính thức, cùng hậu xử lý với bản nộp:
  cls     detection đã ghép GT (Hungarian <= 15 px, t18) -> xác suất lớp = one-hot nhãn GT (giữ det_score, p_tế bào, vị trí)
  junk    xoá detection RÁC (cách mọi GT > 33 px)
  dup     xoá BẢN TRÙNG (không được ghép GT nhưng cách GT <= 33 px)
  center  dời detection đã ghép về đúng tâm GT
  rank    detection đã ghép: det_score = 1 và p_tế bào = 1 (xếp hạng tế bào thật lên trên mọi thứ khác, không đổi lớp)
  recall  thêm các GT bị detector bỏ sót (one-hot, det = trung vị của detection đúng)
Báo: (1) từng oracle RIÊNG so với hệ thống thật; (2) CỘNG DỒN theo thứ tự cls -> junk -> dup -> rank -> center -> recall; (3) AP từng lớp
cho thật / oracle cls / oracle junk+dup; (4) theo slide: mAP thật vs oracle cls (slide nào mất nhiều vì phân loại).
Chạy:  python src/ablation_study/t77_oracle.py --preds MS_bg --la_tau 1
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import OUT, ANN_DIR, CLASSES, to_geom, slide_of                  # noqa: E402
from t51_submit import load_probs, adjust, class_prior, merge_groups, make_rows, official_map   # noqa: E402

N = len(CLASSES)


def score(b, P, a, gts, per_class=False):
    if a.merge_px:
        keep, M = merge_groups(b, a.merge_px, "mix")
        b, P = b.iloc[keep].reset_index(drop=True), M @ P
    df = make_rows(b, P, a.topk, a.alpha, 100.0, a.gamma, a.dedup)
    m = official_map(df, gts)["map"]
    if not per_class:
        return m
    ap = {}
    for c in range(N):
        g = gts[gts["class"] == c]
        ap[CLASSES[c]] = official_map(df[df["class"] == c], g)["map"] if len(g) else np.nan
    return m, ap


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--preds", default="MS_bg"); ap_.add_argument("--la_tau", type=float, default=1.0)
    ap_.add_argument("--merge_px", type=float, default=16.0); ap_.add_argument("--topk", type=int, default=8)
    ap_.add_argument("--alpha", type=float, default=1.25); ap_.add_argument("--gamma", type=float, default=1.0); ap_.add_argument("--dedup", type=float, default=8.0)
    a = ap_.parse_args()
    base, P = load_probs([a.preds])
    P = adjust(P, a.la_tau, 0.0, None, class_prior())
    v = (base.split == "val").to_numpy()
    b0, P0 = base[v].reset_index(drop=True), P[v]
    ann = pd.read_csv(ANN_DIR / "val.csv"); ann = ann[ann.image_filename.isin(set(b0.image_filename))].reset_index(drop=True)
    gts = ann[["image_filename", "x", "y", "width", "height", "class"]]
    gxy = to_geom(ann[["x", "y"]].to_numpy())
    near, gidx = np.full(len(b0), np.inf), np.full(len(b0), -1)
    by = {f: np.flatnonzero(ann.image_filename.to_numpy() == f) for f in ann.image_filename.unique()}
    for f, idx in b0.groupby("image_filename").indices.items():
        if f in by:
            d, j = cKDTree(gxy[by[f]]).query(b0[["x", "y"]].to_numpy()[idx]); near[idx], gidx[idx] = d, by[f][j]
    y = b0.y_label.to_numpy().astype(int); matched = y >= 0
    junk, dup = near > 33, (~matched) & (near <= 33)
    # GT bị sót: GT không có detection nào được ghép tới (theo nhãn + gần nhất)
    hit = np.zeros(len(ann), bool); hit[gidx[matched]] = True
    miss = np.flatnonzero(~hit)
    print(f"val: {len(b0)} detection | {matched.sum()} ghép GT | {junk.sum()} rác | {dup.sum()} bản trùng | GT {len(ann)}, bị sót ~{len(miss)}")

    def apply(ops):
        b, Pm = b0.copy(), P0.copy()
        keep = np.ones(len(b), bool)
        if "cls" in ops:
            Pm[matched] = np.eye(N)[y[matched]]
        if "rank" in ops:
            b.loc[matched, "det_score"] = 1.0; b.loc[matched, "plab"] = 1.0
        if "center" in ops:
            b.loc[matched, "x"] = gxy[gidx[matched], 0]; b.loc[matched, "y"] = gxy[gidx[matched], 1]
        if "junk" in ops:
            keep &= ~junk
        if "dup" in ops:
            keep &= ~dup
        b, Pm = b[keep].reset_index(drop=True), Pm[keep]
        if "recall" in ops and len(miss):
            add = pd.DataFrame(dict(image_filename=ann.image_filename.to_numpy()[miss], x=gxy[miss, 0], y=gxy[miss, 1],
                                    det_score=float(np.median(b0.det_score[matched])), plab=1.0))
            b = pd.concat([b, add], ignore_index=True); Pm = np.vstack([Pm, np.eye(N)[ann["class"].to_numpy()[miss].astype(int)]])
        return b, Pm

    real, ap_real = score(b0, P0, a, gts, True)
    print(f"\n== HỆ THỐNG THẬT (τ = {a.la_tau}, gộp {a.merge_px:g} px, top-{a.topk}, γ = {a.gamma}): mAP val {real:.4f}")
    print("\n[1] TỪNG ORACLE RIÊNG (sửa hoàn hảo 1 nguồn lỗi):")
    solo = {}
    for op in ("cls", "junk", "dup", "rank", "center", "recall"):
        solo[op] = score(*apply({op}), a, gts)
        print(f"   {op:7s} -> {solo[op]:.4f}  ({solo[op] - real:+.4f})")
    print("\n[2] CỘNG DỒN:")
    ops, prev = set(), real
    for op in ("cls", "junk", "dup", "rank", "center", "recall"):
        ops.add(op); m = score(*apply(ops), a, gts)
        print(f"   + {op:7s} -> {m:.4f}  ({m - prev:+.4f})"); prev = m
    _, ap_cls = score(*apply({"cls"}), a, gts, True)
    _, ap_fp = score(*apply({"junk", "dup"}), a, gts, True)
    _, ap_both = score(*apply({"cls", "junk", "dup"}), a, gts, True)
    t = pd.DataFrame(dict(n_gt=ann["class"].value_counts().reindex(range(N)).fillna(0).astype(int).to_numpy(), AP_real=ap_real.values(),
                          AP_oracle_cls=ap_cls.values(), AP_oracle_junk_dup=ap_fp.values(), AP_oracle_all3=ap_both.values()), index=CLASSES)
    t["lost_cls"] = t.AP_oracle_cls - t.AP_real; t["lost_junk_dup"] = t.AP_oracle_junk_dup - t.AP_real
    pd.set_option("display.width", 220)
    print("\n[3] AP TỪNG LỚP (mất vì phân loại = oracle_cls − thật; mất vì rác + trùng = oracle_junk_dup − thật):")
    print(t.round(4).to_string())
    print("\n[4] THEO SLIDE (mAP chỉ trên ảnh của slide đó):")
    rows = []
    for s in sorted(b0.image_filename.map(slide_of).unique()):
        ims = set(b0.image_filename[b0.image_filename.map(slide_of) == s])
        g = gts[gts.image_filename.isin(ims)]
        if len(g) < 20:
            continue
        sel = lambda bb, PP: (bb[bb.image_filename.isin(ims)].reset_index(drop=True), PP[bb.image_filename.isin(ims).to_numpy()])
        rows.append(dict(slide=s, n_gt=len(g), real=score(*sel(b0, P0), a, g), oracle_cls=score(*sel(*apply({"cls"})), a, g),
                         oracle_junk_dup=score(*sel(*apply({"junk", "dup"})), a, g)))
    S = pd.DataFrame(rows); S["lost_cls"] = S.oracle_cls - S.real; S["lost_junk_dup"] = S.oracle_junk_dup - S.real
    print(S.sort_values("lost_cls", ascending=False).round(4).to_string(index=False))
    d = OUT / "t77_oracle"; d.mkdir(parents=True, exist_ok=True)
    t.to_csv(d / f"{a.preds}_per_class.csv", float_format="%.4f"); S.to_csv(d / f"{a.preds}_per_slide.csv", index=False, float_format="%.4f")
    print("->", d)
