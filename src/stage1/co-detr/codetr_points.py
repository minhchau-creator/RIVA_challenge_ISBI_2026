"""Gộp box theo lớp của Co-DETR top 1 thành ĐIỂM TẾ BÀO (mỗi nhân một điểm, không phân lớp).
Vào:  top1_raw.csv do infer_codetr.py ghi (image_filename,x,y,conf,class; toạ độ nhãn).
Ra:   <WORK>/raw_<name>.csv (cột score, cho eval_points.py) và <WORK>/cells_<name>.csv (cột det_score, cho attach_labels_to_points.py); toạ độ hình học.
      <WORK>/raw_<name>cls.csv: mọi box kèm lớp, toạ độ hình học (điểm lớp s_c cho bước hợp nhất ở stage 3).
Chạy: python -u src/stage1/co-detr/codetr_points.py --inp top1_raw.csv --name top1
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # src: config.py


# Gộp các box của mọi lớp thành MỘT điểm cho mỗi nhân, rồi ghi raw_<name>.csv và cells_<name>.csv (toạ độ hình học).
# Cách gộp: xét box điểm cao trước; mọi box chưa gộp nằm trong merge_radius px quanh nó thì gộp thành một cụm.
# Điểm của cụm: tâm = trung bình tâm các box (trọng số conf), score = conf lớn nhất.
def boxes_to_points(boxes_path, name, merge_radius, max_points):
    from scipy.spatial import cKDTree
    from config import WORK, to_geom

    boxes = pd.read_csv(boxes_path)
    rows = []
    for image_name, image_boxes in boxes.groupby("image_filename"):
        image_boxes = image_boxes.sort_values("conf", ascending=False)
        xy = image_boxes[["x", "y"]].to_numpy()
        conf = image_boxes["conf"].to_numpy()
        tree = cKDTree(xy)
        merged = np.zeros(len(xy), dtype=bool)                     # True = box đã thuộc một cụm

        for i in range(len(xy)):
            if merged[i]:
                continue
            cluster = [j for j in tree.query_ball_point(xy[i], merge_radius) if not merged[j]]
            merged[cluster] = True
            x, y = conf[cluster] @ xy[cluster] / conf[cluster].sum()
            rows.append((image_name, x, y, conf[i]))

    points = pd.DataFrame(rows, columns=["image_filename", "x", "y", "score"])
    points[["x", "y"]] = to_geom(points[["x", "y"]].to_numpy())
    points = points.sort_values(["image_filename", "score"], ascending=[True, False])
    points = points.groupby("image_filename").head(max_points)     # giữ max_points điểm cao nhất mỗi ảnh
    points.to_csv(WORK / f"raw_{name}.csv", index=False, float_format="%.6f")
    points.rename(columns={"score": "det_score"}).to_csv(WORK / f"cells_{name}.csv", index=False, float_format="%.6f")
    print(f"-> raw_{name}.csv, cells_{name}.csv: {len(points)} điểm", flush=True)


# Ghi điểm lớp s_c của Co-DETR cho stage 3: giữ nguyên mọi box và thứ tự, chỉ đổi sang toạ độ hình học, đổi tên conf -> score.
def save_class_scores(boxes_path, name):
    from config import WORK, to_geom

    boxes = pd.read_csv(boxes_path)
    boxes[["x", "y"]] = to_geom(boxes[["x", "y"]].to_numpy())
    boxes = boxes.rename(columns={"conf": "score"})[["image_filename", "x", "y", "score", "class"]]
    boxes.to_csv(WORK / f"raw_{name}cls.csv", index=False, float_format="%.6f")
    print(f"-> raw_{name}cls.csv: {len(boxes)} box", flush=True)


# Đọc tham số dòng lệnh.
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inp", required=True, help="file box theo lớp (top1_raw.csv)")
    parser.add_argument("--name", required=True, help="tên detector: ra raw_<name>.csv và cells_<name>.csv trong WORK")
    parser.add_argument("--r", type=float, default=8.0, help="gộp box có tâm cách nhau <= số px này")
    parser.add_argument("--max_pts", type=int, default=500, help="số điểm tối đa mỗi ảnh")
    args = parser.parse_args()
    boxes_to_points(args.inp, args.name, args.r, args.max_pts)
    save_class_scores(args.inp, args.name)
