"""GHÉP điểm tế bào ĐÃ TINH CHỈNH (MeanHead dời tâm + Tier66 chấm lại điểm, hậu xử lý Center-DETR của bạn) vào pipeline 0.18623. CPU ~3 phút.
Vào: --refined <cells_codetr_refined.csv | cells_mean_tier66_*.csv> (image_filename, x, y, det_score; toạ độ HÌNH HỌC, cùng label_bias với mình).
Ghép 1-1 (Hungarian, <= 25 px) mỗi detection của pred v6 (MS_bgC_t90_flat_allR_cw0) với một điểm tinh chỉnh, giữ nguyên xác suất lớp v6
(tâm dời <= 20 px nên crop 224 gần như không đổi), ghi các biến thể pred cho t51:
  _rs   : det = điểm mới (Tier66)            _rp  : tâm = tâm mới (MeanHead)
  _rsp  : cả hai                             _rgp : tâm mới + det = sqrt(det cũ · điểm mới)
Chạy:  bash -c "source configs/riva_env.sh && python -u src/ablation_study/exp_refined_cells.py --refined /kaggle/input/<...>/cells_codetr_refined.csv"
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK   # noqa: E402

BASE = "MS_bgC_t90_flat_allR_cw0"


def main(a):
    P = pd.read_csv(WORK / "stage4" / f"pred_{BASE}.csv"); R = pd.read_csv(a.refined)
    assert {"image_filename", "x", "y", "det_score"} <= set(R.columns), f"thiếu cột trong {a.refined}: {list(R.columns)}"
    R = R.drop_duplicates(["image_filename", "x", "y"]).reset_index(drop=True)
    det = ~P.source_gt.astype(bool).to_numpy(); j_of = np.full(len(P), -1)
    byR = {f: g for f, g in R.groupby("image_filename")}
    for f, ii in P[det].groupby("image_filename").indices.items():
        ii = np.flatnonzero(det)[ii]
        if f not in byR:
            continue
        g = byR[f]; d = cdist(P.loc[ii, ["x", "y"]].to_numpy(float), g[["x", "y"]].to_numpy(float))
        r, c = linear_sum_assignment(np.where(d <= a.max_px, d, 1e6)); ok = d[r, c] <= a.max_px
        j_of[ii[r[ok]]] = g.index.to_numpy()[c[ok]]
    m = j_of >= 0; J = j_of[m]
    shift = np.hypot(P.x.values[m] - R.x.values[J], P.y.values[m] - R.y.values[J])
    old, new = P.det_score.values[m], R.det_score.values[J]
    print(f"[ref] {R.image_filename.nunique()} ảnh, {len(R)} điểm tinh chỉnh | ghép {m.sum()} / {det.sum()} detection ({100 * m.mean() / det.mean():.1f}%)", flush=True)
    print(f"[ref] tâm dời: trung vị {np.median(shift):.2f} px, p90 {np.percentile(shift, 90):.2f} | Spearman(det cũ, điểm mới) "
          f"{pd.Series(old).rank().corr(pd.Series(new).rank()):.3f} | trung vị det cũ {np.median(old):.3f} -> mới {np.median(new):.3f}", flush=True)
    by_split = P[det & m].groupby("split").size().to_dict(); print(f"[ref] ghép theo split: {by_split}", flush=True)
    for sfx, use_s, use_p, geo in (("rs", 1, 0, 0), ("rp", 0, 1, 0), ("rsp", 1, 1, 0), ("rgp", 1, 1, 1)):
        Q = P.copy(); idx = np.flatnonzero(m)
        if use_p:
            Q.loc[idx, "x"] = R.x.values[J]; Q.loc[idx, "y"] = R.y.values[J]
        if use_s:
            Q.loc[idx, "det_score"] = np.sqrt(np.clip(old, 1e-6, 1) * np.clip(new, 1e-6, 1)) if geo else new
        Q.to_csv(WORK / "stage4" / f"pred_{BASE}_{sfx}.csv", index=False, float_format="%.6f")
    print("=== DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--refined", required=True); ap.add_argument("--max_px", type=float, default=25.0)
    main(ap.parse_args())
