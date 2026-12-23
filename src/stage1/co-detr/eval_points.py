"""Chấm riêng detector trên val, không xét lớp: AP không phân lớp (bộ chấm chính thức) và recall@15 px.
Vào:  <WORK>/raw_<name>.csv do codetr_points.py ghi (toạ độ hình học, cột score) và annotations/val.csv.
Chạy: python -u src/stage1/co-detr/eval_points.py --names top1
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))                # src: config.py
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stage3"))     # src/stage3: t51_submit.py (bộ chấm)


# Chấm riêng detector trên val, không xét lớp: AP (bộ chấm chính thức) và recall@15 px.
def evaluate(names):
    from scipy.spatial import cKDTree
    from config import WORK, ANN_DIR, to_label
    from t51_submit import official_map

    truth = pd.read_csv(ANN_DIR / "val.csv")
    truth_one_class = truth[["image_filename", "x", "y", "width", "height"]].assign(**{"class": 0})

    for name in names:
        points = pd.read_csv(WORK / f"raw_{name}.csv")
        points = points[points.image_filename.isin(truth.image_filename)].copy()
        points[["x", "y"]] = to_label(points[["x", "y"]].to_numpy())   # về toạ độ nhãn để so với GT

        # AP: mỗi ảnh lấy 100 điểm cao nhất, coi là box 100 x 100 cùng lớp 0.
        top100 = points.sort_values("score", ascending=False).groupby("image_filename").head(100)
        predictions = top100[["image_filename", "x", "y"]].assign(width=100.0, height=100.0, conf=top100.score, **{"class": 0})
        average_precision = official_map(predictions, truth_one_class)["map"]

        # recall@15: bao nhiêu nhân GT có một điểm dự đoán cách không quá 15 px.
        hits = 0
        for image_name, nuclei in truth.groupby("image_filename"):
            tree = cKDTree(points[points.image_filename == image_name][["x", "y"]].to_numpy())
            distances, _ = tree.query(nuclei[["x", "y"]].to_numpy())
            hits += (distances <= 15).sum()
        recall = hits / len(truth)

        print(f"[{name}] AP không phân lớp {average_precision:.4f} | recall@15 {recall:.3f}", flush=True)


# Đọc tham số dòng lệnh.
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", default=["top1"])
    evaluate(parser.parse_args().names)
