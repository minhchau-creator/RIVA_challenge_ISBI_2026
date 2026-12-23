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


# Tính trung bình và độ lệch chuẩn của các số đo hình thái nhân, trên các nhân có nhãn của ảnh train.
def main(args):
    # KHỐI 1. Chọn các nút train có nhãn thật (y_label >= 0; nút detector không khớp nhãn có y_label = -1 nên bị bỏ).
    nodes = pd.read_csv(WORK / args.nodes)
    labeled_nodes = nodes[(nodes.y_label >= 0) & (nodes.split == "train")]

    # KHỐI 2. Đọc bảng nhân do CellposeSAM tạo (mọi ảnh trong một bảng), rồi chia thành một bảng nhỏ cho mỗi ảnh.
    all_nuclei = pd.read_csv(WORK / "nuclei.csv")
    nuclei_of_image = dict(tuple(all_nuclei.groupby("image_filename")))

    # KHỐI 3. Mỗi ảnh: đo hình thái của từng nút (6 số đo) và chỉ giữ nút tìm được nhân trong mask.
    measurements_per_image = []
    for image_name, image_nodes in labeled_nodes.groupby("image_filename"):
        node_xy = image_nodes[["x", "y"]].to_numpy()
        mask = load_mask(image_name)
        measurements, has_mask = morph_raw(node_xy, mask, nuclei_of_image.get(image_name))
        measurements_per_image.append(measurements[has_mask])

    # KHỐI 4. Gộp mọi ảnh, tính trung bình và độ lệch chuẩn của từng số đo, ghi ra morph_stats.json.
    all_measurements = np.concatenate(measurements_per_image)
    stats = {
        "mean": all_measurements.mean(axis=0).tolist(),
        "std": (all_measurements.std(axis=0) + 1e-6).tolist(),      # +1e-6 để sau này chia không bị chia cho 0
        "n": len(all_measurements),
    }
    MORPH_STATS.write_text(json.dumps(stats))
    print(f"-> {MORPH_STATS} ({len(all_measurements)} tế bào train có mask)", flush=True)


# Đọc tham số dòng lệnh.
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--nodes", default="nodes.csv")
    main(ap.parse_args())
