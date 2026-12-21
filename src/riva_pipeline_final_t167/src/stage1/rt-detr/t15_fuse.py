"""TẦNG 1 · bước 5 — Gộp các detector class-agnostic (toạ độ HÌNH HỌC).
- Duyệt điểm theo score giảm dần; mỗi điểm chưa gán mở một cụm, rồi lấy từ MỖI model khác tối đa 1 điểm chưa gán gần nhất trong FUSE_PX (12 px).
- Tâm cụm = trung bình có trọng số theo score. Score cụm = tổng score / số model (điểm chỉ 1 model thấy vẫn giữ, nhưng score bị hạ).
- Không dùng mask nhân để gộp (CellposeSAM đôi khi gộp 2 nhân thật thành 1 mask).
- Chạy được với 1 detector (khi đó chỉ lọc theo --min_score).

Chạy:  python src/stage1/rt-detr/t15_fuse.py --raw rtdetr_x_p2 codino
Kết quả: <RIVA3_WORK>/fused.csv : image_filename, x, y, det_score, n_models, score_<model>...
"""
# THƯ VIỆN
import argparse

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from config import WORK, FUSE_PX


# Gộp các điểm gần nhau (từ một hay nhiều detector) thành một điểm cho một ảnh.
def fuse_image(pts, n_models, radius):
    """pts: DataFrame x, y, score, model (0..M-1) của 1 ảnh -> list (x, y, det_score, n_models, scores theo model)."""
    order = np.argsort(-pts.score.to_numpy(), kind="stable")
    xy = pts[["x", "y"]].to_numpy(); sc = pts.score.to_numpy(); md = pts.model.to_numpy()
    trees = {m: (cKDTree(xy[md == m]), np.flatnonzero(md == m)) for m in range(n_models) if (md == m).any()}
    used = np.zeros(len(pts), bool)
    out = []
    # Duyệt từ điểm tin cậy cao nhất xuống.
    for i in order:
        if used[i]:
            continue
        members = [i]; used[i] = True
        for m, (tree, idx) in trees.items():
            if m == md[i]:
                continue
            for j in sorted(tree.query_ball_point(xy[i], radius), key=lambda j: np.hypot(*(xy[idx[j]] - xy[i]))):
                if not used[idx[j]]:
                    members.append(idx[j]); used[idx[j]] = True
                    break
        # Tâm mới là trung bình có trọng số theo điểm tin cậy.
        w = sc[members]
        c = (xy[members] * w[:, None]).sum(0) / max(w.sum(), 1e-12)
        per = np.zeros(n_models); per[md[members]] = sc[members]
        out.append((c[0], c[1], w.sum() / n_models, len(members), *per))
    return out


# CHƯƠNG TRÌNH CHÍNH: đọc các file raw_*.csv, gộp từng ảnh, ghi fused.csv.
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="+", required=True, help="tên trong raw_<tên>.csv")
    ap.add_argument("--radius", type=float, default=FUSE_PX)
    ap.add_argument("--min_score", type=float, default=0.001)
    ap.add_argument("--out", default="fused.csv")
    a = ap.parse_args()
    dfs = []
    for m, n in enumerate(a.raw):
        d = pd.read_csv(WORK / f"raw_{n}.csv")[["image_filename", "x", "y", "score"]]
        d = d[d.score >= a.min_score].copy(); d["model"] = m
        dfs.append(d); print(f"{n}: {len(d)} điểm, {d.image_filename.nunique()} ảnh")
    allp = pd.concat(dfs, ignore_index=True)
    rows = []
    for f, g in allp.groupby("image_filename"):
        rows += [(f, *r) for r in fuse_image(g.reset_index(drop=True), len(a.raw), a.radius)]
    cols = ["image_filename", "x", "y", "det_score", "n_models"] + [f"score_{n}" for n in a.raw]
    out = pd.DataFrame(rows, columns=cols)
    out.to_csv(WORK / a.out, index=False, float_format="%.6f")
    print(f"-> {WORK / a.out}: {len(out)} điểm ({len(out) / max(1, out.image_filename.nunique()):.0f}/ảnh); "
          f"theo số model thấy: {out.n_models.value_counts().sort_index().to_dict()}")
