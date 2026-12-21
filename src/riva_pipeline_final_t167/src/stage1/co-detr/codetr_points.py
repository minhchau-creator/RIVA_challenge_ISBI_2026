"""Chuyển box theo lớp của Center-DETR -> ĐIỂM TẾ BÀO không phân lớp (thay RT-DETR, KHÔNG trộn xác suất lớp của họ vào phân loại):
gộp các box (mọi lớp < --ncls) có tâm cách nhau <= --r px (duyệt theo conf giảm dần), tâm = TB có trọng số conf, det = conf LỚN NHẤT trong cụm
('đây là một tế bào được gán nhãn'). Đổi toạ độ nhãn -> hình học. Ghi <WORK>/raw_<name>.csv (cho t113) và <WORK>/cells_<name>.csv (cho t18).
Chạy (env ai4cytology):  python -u src/stage1/co-detr/codetr_points.py --inp logs/codetr_raw_val.csv --name codetr_val
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # src (config.py)
from config import WORK, to_geom   # noqa: E402


# Gộp các khung chồng nhau (mọi lớp) thành MỘT điểm cho mỗi nhân.
def main(a):
    # Bước 1: đọc khung.
    d = pd.read_csv(a.inp); d = d[d["class"] < a.ncls].reset_index(drop=True); rows = []
    if not len(d):
        raise SystemExit(f"[pts] {a.inp} không có box nào (bước suy luận Co-DETR lỗi?) -> dừng")
    print(f"[pts] {len(d)} box, {d.image_filename.nunique()} ảnh | box / lớp: {d['class'].value_counts().sort_index().to_dict()}", flush=True)
    # Bước 2: duyệt khung điểm cao trước, gom các khung cách <= 8 px.
    for f, g in d.groupby("image_filename"):
        g = g.sort_values("conf", ascending=False); xy = g[["x", "y"]].to_numpy(float); s = g.conf.to_numpy(float)
        tr = cKDTree(xy); alive = np.ones(len(g), bool)
        for i in range(len(g)):
            if not alive[i]:
                continue
            nb = [j for j in tr.query_ball_point(xy[i], a.r) if alive[j]]; alive[nb] = False; w = s[nb]
            rows.append((f, *(w @ xy[nb] / w.sum()), s[i]))
    p = pd.DataFrame(rows, columns=["image_filename", "x", "y", "score"]); g = to_geom(p[["x", "y"]].to_numpy()); p["x"], p["y"] = g[:, 0], g[:, 1]
    # Bước 3: đổi sang toạ độ hình học và lưu.
    p = p.sort_values(["image_filename", "score"], ascending=[True, False]).groupby("image_filename").head(a.max_pts).reset_index(drop=True)
    p.to_csv(WORK / f"raw_{a.name}.csv", index=False, float_format="%.6f")
    p.rename(columns={"score": "det_score"}).to_csv(WORK / f"cells_{a.name}.csv", index=False, float_format="%.6f")
    print(f"-> raw_{a.name}.csv / cells_{a.name}.csv: {len(p)} điểm ({len(p) / p.image_filename.nunique():.0f} / ảnh), det trung vị {p.score.median():.4f}", flush=True)


if __name__ == "__main__":
    # Đọc tham số dòng lệnh.
    ap = argparse.ArgumentParser(); ap.add_argument("--inp", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--ncls", type=int, default=8); ap.add_argument("--r", type=float, default=8.0); ap.add_argument("--max_pts", type=int, default=500)
    main(ap.parse_args())
