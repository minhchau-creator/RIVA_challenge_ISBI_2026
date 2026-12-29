"""TẦNG 2b · THỐNG KÊ CHUẨN HOÁ HÌNH THÁI NHÂN (bước phụ, chạy 1 lần trước khi tính đặc trưng cho các nút).

Tính trung bình và độ lệch chuẩn của 6 số đo CellposeSAM (morphology_formulas.cellpose_measurements),
chỉ trên các tế bào có nhãn của ảnh TRAIN. standardize_cellpose dùng file này để z-score số đo của mọi nút (train, val, test).
Chỉ lấy thống kê từ ảnh train để không rò thông tin val / test.

Vào:  <WORK>/nodes.csv  (stage 1, attach_labels_to_points: cột image_filename, split, x, y, y_label)
      <WORK>/nuclei.csv (bảng nhân CellposeSAM của mọi ảnh)  + mask CellposeSAM của từng ảnh (config.load_mask)
Ra:   <WORK>/morph_stats.json = {"mean": [6 số], "std": [6 số], "n": số tế bào train có mask}

Chạy:  python -u src/stage2/stage_2b_morphology/morph_stats.py --nodes nodes.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import WORK, load_mask   # noqa: E402
from stage2.stage_2b_morphology.morphology_formulas import MORPH_STATS, cellpose_measurements   # noqa: E402


def compute_morph_stats(nodes_file="nodes.csv"):
    """Trả dict {"mean", "std", "n"} của 6 số đo hình thái trên tế bào có nhãn của ảnh train."""
    # Khối 1: nút train có nhãn thật (y_label ≥ 0; detection không ghép được nhãn có y_label = −1 nên bị bỏ).
    nodes = pd.read_csv(WORK / nodes_file)
    labeled_nodes = nodes[(nodes.y_label >= 0) & (nodes.split == "train")]

    # Khối 2: bảng nhân CellposeSAM của mọi ảnh, tách thành một bảng nhỏ cho mỗi ảnh.
    nuclei_of_image = dict(tuple(pd.read_csv(WORK / "nuclei.csv").groupby("image_filename")))

    # Khối 3: mỗi ảnh, đo 6 số hình thái của từng nút; chỉ giữ nút tìm được nhân trong mask.
    measurements_per_image = []
    for image_name, image_nodes in labeled_nodes.groupby("image_filename"):
        measurements, has_mask = cellpose_measurements(image_nodes[["x", "y"]].to_numpy(), load_mask(image_name), nuclei_of_image.get(image_name))
        measurements_per_image.append(measurements[has_mask])

    # Khối 4: gộp mọi ảnh, trung bình và độ lệch chuẩn của từng số đo (+1e-6 để không chia cho 0 khi chuẩn hoá).
    values = np.concatenate(measurements_per_image)
    return {"mean": values.mean(0).tolist(), "std": (values.std(0) + 1e-6).tolist(), "n": len(values)}


def main(a):
    if MORPH_STATS.exists() and not a.overwrite:
        print(f"{MORPH_STATS} đã có, bỏ qua (thêm --overwrite để tính lại)", flush=True)
        return
    stats = compute_morph_stats(a.nodes)
    MORPH_STATS.write_text(json.dumps(stats))
    print(f"-> {MORPH_STATS} ({stats['n']} tế bào train có mask)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", default="nodes.csv")
    ap.add_argument("--overwrite", action="store_true", help="ghi đè morph_stats.json đã có")
    main(ap.parse_args())
