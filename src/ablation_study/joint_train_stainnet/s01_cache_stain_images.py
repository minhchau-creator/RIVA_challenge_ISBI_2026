"""BLOCK 1 (pipeline_2) — Chạy StainNet MỘT LẦN cho mọi ảnh trong nodes.csv và lưu .npy, để s02 đọc crop nhanh khi huấn luyện đầu cuối.
(Huấn luyện đầu cuối lấy crop của rất nhiều ảnh khác nhau mỗi bước; chạy StainNet trên CPU mỗi lần sẽ chậm gấp nhiều lần phần GPU.)

Chạy:  python -u src/ablation_study/joint_train_stainnet/s01_cache_stain_images.py
Thử nhỏ: thêm --nodes_csv nodes_limit.csv
Kết quả: <RIVA_WORK>/stain_imgs/<tên ảnh>.png.npy  (~3 MB mỗi ảnh nếu ảnh 1024x1024). Có thể chạy lại: ảnh đã có file thì bỏ qua.
"""
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm

from _common import WORK, STAIN_DIR, load_image, stainnet_normalize

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes_csv", default="nodes.csv")
    a = ap.parse_args()
    names = sorted(pd.read_csv(WORK / a.nodes_csv).image_filename.unique())
    STAIN_DIR.mkdir(exist_ok=True)
    todo = [n for n in names if not (STAIN_DIR / (n + ".npy")).exists()]
    print(f"{len(names)} ảnh, cần làm {len(todo)}")
    for n in tqdm(todo):
        np.save(STAIN_DIR / (n + ".npy"), stainnet_normalize(load_image(n)))
    print("Đã lưu vào", STAIN_DIR)
