"""Nhập các module của riva_pipeline_ver1 (dùng chung config, StainNet, crop, kNN, bộ chấm) để pipeline_2 không phải chép lại."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from config import WORK, load_image
from s01_preprocess import stainnet_normalize

STAIN_DIR = WORK / "stain_imgs"          # ảnh đã qua StainNet, lưu .npy (đọc mmap rất nhanh, không phải chạy StainNet lúc huấn luyện)


def get_stain_image(name):
    """Ảnh StainNet uint8 (H, W, 3); ưu tiên file cache của s01, không có thì tính trực tiếp."""
    p = STAIN_DIR / (name + ".npy")
    return np.load(p, mmap_mode="r") if p.exists() else stainnet_normalize(load_image(name))
