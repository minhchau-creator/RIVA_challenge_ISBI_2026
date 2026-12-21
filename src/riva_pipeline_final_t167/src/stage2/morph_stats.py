"""Stage 2 · bước phụ: thống kê chuẩn hoá hình thái nhân (mean / std trên tế bào có nhãn của ảnh TRAIN) -> <RIVA3_WORK>/morph_stats.json.
(Trước đây nằm trong t21_tokens.py; tách riêng để pipeline tốt nhất không phải chạy t21.) Cần nodes.csv (t18) + nuclei.csv (t10) + mask (s00).
Chạy:  python -u src/stage2/morph_stats.py [--nodes nodes.csv]
"""
# THƯ VIỆN
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, load_mask   # noqa: E402
from features import morph_raw, MORPH_STATS   # noqa: E402


# Tính trung bình và độ lệch chuẩn của số đo nhân trên tế bào train.
def main(a):
    nodes = pd.read_csv(WORK / a.nodes); lab = nodes[(nodes.y_label >= 0) & (nodes.split == "train")]
    nuc = pd.read_csv(WORK / "nuclei.csv"); by = dict(tuple(nuc[nuc.image_filename.isin(set(lab.image_filename))].groupby("image_filename")))
    raws = []
    for f, g in lab.groupby("image_filename"):
        r, h = morph_raw(g[["x", "y"]].to_numpy(), load_mask(f), by.get(f)); raws.append(r[h])
    R0 = np.concatenate(raws)
    MORPH_STATS.write_text(json.dumps(dict(mean=R0.mean(0).tolist(), std=(R0.std(0) + 1e-6).tolist(), n=len(R0))))
    print(f"-> {MORPH_STATS} ({len(R0)} tế bào train có mask)", flush=True)


# Đọc tham số dòng lệnh.
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--nodes", default="nodes.csv")
    main(ap.parse_args())
