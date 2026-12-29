"""T113 · SO SÁNH CÁC CHECKPOINT / CẤU HÌNH RT-DETR (một detector, chỉ RIVA) trên val, KHÔNG phân lớp (CPU, ~2 phút).
Với mỗi raw_<tên>.csv: số điểm / ảnh, recall@15 / @33 px (mọi lớp + SCC, ENDO, HSIL, ASCH), AP KHÔNG phân lớp mAP50-95 / mAP50 (box 100, bộ chấm chính thức,
điểm = score detector, giới hạn 100 điểm / ảnh như bộ chấm) -> detector nào vừa bắt nhiều GT vừa xếp hạng tốt.
Chạy:  python -u src/ablation_study/t113_det_compare.py --raws rtdetr_x_nbs16 nbs16_mid nbs16_q300_val rtdetr_x_cp_lr1e5 rtdetr_x_ft rtdetr_x_cp
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, ANN_DIR, CLASSES, to_geom, to_label   # noqa: E402
from t51_submit import official_map                             # noqa: E402


def main(a):
    ann = pd.read_csv(ANN_DIR / "val.csv"); vimg = set(ann.image_filename); gxy = to_geom(ann[["x", "y"]].to_numpy()); gc = ann["class"].to_numpy()
    g0 = ann[["image_filename", "x", "y", "width", "height"]].assign(**{"class": 0}); rows = []
    for nm in a.raws:
        p = WORK / f"raw_{nm}.csv"
        if not p.exists():
            print(f"(không có {p.name})"); continue
        d = pd.read_csv(p); d = d[d.image_filename.isin(vimg)].reset_index(drop=True)
        dist = np.full(len(ann), np.inf)
        for f, idx in ann.groupby("image_filename").indices.items():
            t = d[d.image_filename == f][["x", "y"]].to_numpy(float)
            if len(t):
                dist[idx] = cKDTree(t).query(gxy[idx])[0]
        lab = to_label(d[["x", "y"]].to_numpy(float))
        pr = pd.DataFrame(dict(image_filename=d.image_filename, x=lab[:, 0], y=lab[:, 1], width=100.0, height=100.0, conf=d.score, **{"class": 0}))
        pr = pr.sort_values("conf", ascending=False).groupby("image_filename").head(100)
        m = official_map(pr, g0)
        r = dict(raw=nm, diem_moi_anh=len(d) / d.image_filename.nunique(), AP_khongPL=m["map"], AP50_khongPL=m["map_50"], rec15=np.mean(dist <= 15), rec33=np.mean(dist <= 33))
        for c in ("SCC", "ENDO", "HSIL", "ASCH"):
            k = gc == CLASSES.index(c); r[f"{c}@15/33"] = f"{np.mean(dist[k] <= 15):.3f}/{np.mean(dist[k] <= 33):.3f}"
        rows.append(r); print(f"[t113] {nm}: AP không phân lớp {m['map']:.4f} | rec15 {r['rec15']:.3f}", flush=True)
    pd.set_option("display.width", 250); print("\n" + pd.DataFrame(rows).set_index("raw").round(4).to_string(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--raws", nargs="+", default=["rtdetr_x_nbs16", "nbs16_mid", "nbs16_q300_val", "nbs16_q600_val", "rtdetr_x_cp_lr1e5", "rtdetr_x_ft", "rtdetr_x_cp"])
    main(ap.parse_args())
