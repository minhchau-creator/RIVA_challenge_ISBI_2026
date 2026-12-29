"""T114 · ĐÁNG BAO NHIÊU NẾU DÙNG DETECTOR 1000 QUERY? (CPU, ~3 phút, trước khi dựng lại cả pipeline)
GT 'mới bắt được' = GT val KHÔNG có detection nào của v6 trong 15 px nhưng CÓ điểm của raw_<--new> trong 15 px.
Thêm đúng các điểm đó vào hệ thống v6 (vị trí + det_score THẬT của detector mới, plab = trung vị plab của detection đúng) với 3 giả định xác suất lớp:
  oracle   one-hot lớp GT (trần trên)
  realistic  xác suất trung bình v6 của các tế bào ĐƯỢC phát hiện cùng lớp GT (mô hình phân loại chúng như tế bào cùng lớp khác)
  prior    tần suất lớp (mô hình không biết gì)
và thêm cả mọi điểm KHÔNG gần GT mà detector mới sinh thêm (rác mới, xác suất = trung bình v6 của detection rác) -> cái giá phải trả.
Chạy:  python -u src/ablation_study/t114_recall_gain.py [--new nbs16_q1000_val]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, ANN_DIR, CLASSES, to_geom   # noqa: E402
from t51_submit import load_probs, adjust, class_prior, merge_groups, make_rows, official_map   # noqa: E402

N = len(CLASSES)


def score(b, P, a, gts):
    keep, M = merge_groups(b, a.merge_px, "mix"); b, P = b.iloc[keep].reset_index(drop=True), M @ P
    av = np.full(N, a.alpha); gv = np.full(N, a.gamma)
    for t in a.alpha_cls:
        av[CLASSES.index(t.split(":")[0])] = float(t.split(":")[1])
    for t in a.gamma_cls:
        gv[CLASSES.index(t.split(":")[0])] = float(t.split(":")[1])
    r = official_map(make_rows(b, P, a.topk, av, 100.0, gv, a.dedup), gts)
    return r["map"]


def main(a):
    base, P = load_probs([a.preds]); P = adjust(P, a.la_tau, 0.0, None, class_prior())
    v = (base.split == "val").to_numpy(); b0, P0 = base[v].reset_index(drop=True), P[v]
    ann = pd.read_csv(ANN_DIR / "val.csv"); ann = ann[ann.image_filename.isin(set(b0.image_filename))].reset_index(drop=True)
    gts = ann[["image_filename", "x", "y", "width", "height", "class"]]; gxy = to_geom(ann[["x", "y"]].to_numpy()); gc = ann["class"].to_numpy().astype(int)
    new = pd.read_csv(WORK / f"raw_{a.new}.csv"); new = new[new.image_filename.isin(set(ann.image_filename))].reset_index(drop=True)
    d_old, d_new, j_new = np.full(len(ann), np.inf), np.full(len(ann), np.inf), np.full(len(ann), -1)
    for f, idx in ann.groupby("image_filename").indices.items():
        o = b0[b0.image_filename == f][["x", "y"]].to_numpy(float); n = np.flatnonzero(new.image_filename.to_numpy() == f)
        if len(o):
            d_old[idx] = cKDTree(o).query(gxy[idx])[0]
        if len(n):
            dd, jj = cKDTree(new[["x", "y"]].to_numpy(float)[n]).query(gxy[idx]); d_new[idx], j_new[idx] = dd, n[jj]
    gain = (d_old > 15) & (d_new <= 15)
    print(f"[t114] GT sót với v6: {(d_old > 15).sum()} | detector {a.new} bắt thêm: {gain.sum()} ("
          + ", ".join(f"{CLASSES[c]} {int((gain & (gc == c)).sum())}" for c in range(N) if (gain & (gc == c)).any()) + ")", flush=True)
    sc = new.score.to_numpy()[j_new[gain]]
    print(f"[t114] det_score của điểm mới bắt: trung vị {np.median(sc):.4f} (detection đúng của v6: {np.median(b0.det_score[b0.y_label >= 0]):.4f})", flush=True)
    # điểm rác mới: điểm của detector mới cách mọi detection v6 > 8 px và cách mọi GT > 33 px
    extra = []
    for f, g in new.groupby("image_filename"):
        o = b0[b0.image_filename == f][["x", "y"]].to_numpy(float); xy = g[["x", "y"]].to_numpy(float)
        far_old = cKDTree(o).query(xy)[0] > 8 if len(o) else np.ones(len(g), bool)
        gi = np.flatnonzero(ann.image_filename.to_numpy() == f); far_gt = cKDTree(gxy[gi]).query(xy)[0] > 33 if len(gi) else np.ones(len(g), bool)
        extra.append(g[far_old & far_gt])
    extra = pd.concat(extra, ignore_index=True)
    print(f"[t114] điểm rác MỚI (không gần detection v6 lẫn GT): {len(extra)} ({len(extra) / ann.image_filename.nunique():.0f} / ảnh), det trung vị {extra.score.median():.4f}", flush=True)
    matched = b0.y_label.to_numpy() >= 0; plab = float(np.median(b0.plab[matched]))
    mean_cls = np.vstack([P0[matched & (b0.y_label.to_numpy() == c)].mean(0) if (matched & (b0.y_label.to_numpy() == c)).any() else np.full(N, 1 / N) for c in range(N)])
    junkP = P0[~matched].mean(0); prior = class_prior()
    add_g = pd.DataFrame(dict(image_filename=ann.image_filename.to_numpy()[gain], x=new.x.to_numpy()[j_new[gain]], y=new.y.to_numpy()[j_new[gain]], det_score=sc, plab=plab))
    add_j = pd.DataFrame(dict(image_filename=extra.image_filename, x=extra.x, y=extra.y, det_score=extra.score, plab=float(np.median(b0.plab[~matched]))))
    real = score(b0, P0, a, gts); print(f"\n== v6 thật: mAP val {real:.4f}", flush=True)
    for nm, Pg in (("oracle", np.eye(N)[gc[gain]]), ("realistic", mean_cls[gc[gain]]), ("prior", np.tile(prior, (gain.sum(), 1)))):
        b = pd.concat([b0, add_g], ignore_index=True); Pm = np.vstack([P0, Pg]); m1 = score(b, Pm, a, gts)
        b2 = pd.concat([b, add_j], ignore_index=True); Pm2 = np.vstack([Pm, np.tile(junkP, (len(add_j), 1))]); m2 = score(b2, Pm2, a, gts)
        print(f"   + GT mới bắt ({nm:9s}): {m1:.4f} ({m1 - real:+.4f})  | + cả rác mới: {m2:.4f} ({m2 - real:+.4f})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--preds", default="MS_bg_t90_flat_allR_cw0"); ap.add_argument("--new", default="nbs16_q1000_val")
    ap.add_argument("--la_tau", type=float, default=1.0); ap.add_argument("--merge_px", type=float, default=16.0); ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=1.25); ap.add_argument("--gamma", type=float, default=1.0); ap.add_argument("--dedup", type=float, default=8.0)
    ap.add_argument("--alpha_cls", nargs="*", default=[], help="LỚP:α như t51 (v8: ENDO:0.5 INFL:0.5 LSIL:0.75 NILM:0.75)")
    ap.add_argument("--gamma_cls", nargs="*", default=[], help="LỚP:γ (v8: HSIL:2.5 ASCH:2.5)")
    main(ap.parse_args())
