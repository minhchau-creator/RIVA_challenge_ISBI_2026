"""T174: hai ý tưởng cho bản đầu-cuối có đáng train không? Chỉ chấm lại file val có sẵn, không train, không dùng GPU, không ghi đè file nào.

  A. Chỉnh tâm : kéo tâm mỗi nút về nhân thật gần nhất (<= R px) một phần f của khoảng lệch.
                 f = 1 là trần (tâm hoàn hảo); f nhỏ cho biết chỉ cần học được một phần thì mAP tăng bao nhiêu.
                 Đây là ước lượng LẠC QUAN: nút nền giữ nguyên chỗ, hướng dời luôn đúng.
  B. Tế bào / nền : logit s'' = logit s' + v * logit p_tb (p_tb = 1 - p(nền) của head v5). v = 0 là bản hiện tại.

Chạy:  python -u src/experiments/t174_potential.py
"""
import argparse
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from config import ANN_DIR, METRICS_DIR, OUT, WORK, to_geom

for p in (METRICS_DIR.parent, METRICS_DIR):                                  # bộ chấm chính thức của cuộc thi
    sys.path.insert(0, str(p))
try:
    from riva_metrics import RIVA3C_Tester
except ImportError:
    from metrics import RIVA3C_Tester
official_map = RIVA3C_Tester.compute_mAP

warnings.filterwarnings("ignore", message="Encountered more than 100 detections")
ap = argparse.ArgumentParser()
ap.add_argument("--sub", default=str(OUT / "E2E_T167_FULL_w0.1" / "results_val.csv"), help="file val cần thử")
ap.add_argument("--pred", default=str(WORK / "stage4" / "pred_E2E_T167_FULL.csv"), help="file có cột plab (phần B); thiếu thì bỏ qua B")
ap.add_argument("--r", type=float, default=15.0, help="bán kính ghép nút với nhân thật, px")
ap.add_argument("--f", type=float, nargs="+", default=[0, 0.1, 0.25, 0.5, 1.0])
ap.add_argument("--v", type=float, nargs="+", default=[0.03, 0.1, 0.3])
a = ap.parse_args()

COLS = ["image_filename", "x", "y", "width", "height", "conf", "class"]
sub = pd.read_csv(a.sub)[COLS]
gt = pd.read_csv(ANN_DIR / "val.csv")[COLS[:5] + ["class"]]
gt = gt[gt.image_filename.isin(set(sub.image_filename))].reset_index(drop=True)
print(f"{a.sub}: {len(sub)} dòng, {sub.image_filename.nunique()} ảnh | {len(gt)} nhân thật", flush=True)

xy, gxy = sub[["x", "y"]].to_numpy(float), gt[["x", "y"]].to_numpy(float)
gt_of = gt.groupby("image_filename").indices
shift, gid = np.zeros_like(xy), np.full(len(sub), -1)                       # gid = nhân thật mà nút trúng
for name, rows in sub.groupby("image_filename").indices.items():
    if name in gt_of:
        g = gxy[gt_of[name]]
        d, j = cKDTree(g).query(xy[rows])
        ok = d <= a.r
        shift[rows[ok]] = g[j[ok]] - xy[rows[ok]]
        gid[rows[ok]] = gt_of[name][j[ok]]
node = pd.DataFrame(dict(g=gid, conf=sub.conf, d=np.hypot(*shift.T)))[gid >= 0].sort_values("conf", ascending=False).drop_duplicates("g")
print(f"độ lệch tâm (nút điểm cao nhất của mỗi nhân, {len(node)} nhân): trung vị {node.d.median():.2f} px | TB {node.d.mean():.2f} | p90 {node.d.quantile(.9):.2f}", flush=True)

base = None


def show(tag, df):
    global base
    t = time.time(); m = official_map(df, gt)
    base = m["map"] if base is None else base
    print(f"   {tag:<26} mAP {m['map']:.4f} ({m['map'] - base:+.4f}) | mAP50 {m['map_50']:.4f} | mAP75 {m['map_75']:.4f}   [{time.time() - t:.0f}s]", flush=True)


print("\nA. CHỈNH TÂM (f = phần độ lệch sửa được)", flush=True)
for f in a.f:
    p = xy + f * shift
    show(f"f = {f:g}", sub.assign(x=p[:, 0], y=p[:, 1]))

print("\nB. THÊM Ý KIẾN TẾ BÀO / NỀN", flush=True)
try:
    pred = pd.read_csv(a.pred, usecols=["image_filename", "x", "y", "plab"])
except (FileNotFoundError, ValueError) as e:
    print(f"   bỏ qua: {e}", flush=True)
else:
    pred_of, pxy, geo = pred.groupby("image_filename").indices, pred[["x", "y"]].to_numpy(float), to_geom(xy)
    ptb, dist = np.full(len(sub), np.nan), np.full(len(sub), np.inf)
    for name, rows in sub.groupby("image_filename").indices.items():
        if name in pred_of:
            d, j = cKDTree(pxy[pred_of[name]]).query(geo[rows])
            ptb[rows], dist[rows] = pred.plab.to_numpy()[pred_of[name]][j], d
    print(f"   ghép được p_tb cho {np.mean(dist < 0.5):.1%} dòng (cần gần 100 %)", flush=True)
    if np.mean(dist < 0.5) < 0.95:
        print("   LỖI: toạ độ hai file không khớp, bỏ phần B", flush=True)
    else:
        logit = lambda p: np.log(p) - np.log1p(-p)
        s, q = np.clip(sub.conf.to_numpy(), 1e-6, 1 - 1e-6), np.clip(ptb, 1e-4, 1 - 1e-4)
        for v in a.v:
            show(f"v = {v:g}", sub.assign(conf=1 / (1 + np.exp(-(logit(s) + v * logit(q))))))
print("\n=== DONE t174", flush=True)
