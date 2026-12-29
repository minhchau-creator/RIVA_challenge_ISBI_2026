"""Cấu hình và hàm dùng chung cho toàn bộ pipeline ver1.
Chạy mỗi file trực tiếp:  python src/s03_match_gt.py ...
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def _p(env, default):
    """Cho phép đổi đường dẫn bằng biến môi trường (dùng khi chạy trên server); mặc định giữ cấu trúc ở máy local."""
    return Path(os.environ.get(env, default)).expanduser()


IMG_DIR = _p("RIVA_IMG_DIR", ROOT / "data/riva_preliminar/images")             # train / val / test
ANN_DIR = _p("RIVA_ANN_DIR", ROOT / "data/riva_preliminar/annotations")        # train.csv, val.csv
MASK_DIR = _p("RIVA_MASK_DIR", ROOT / "preprocessed_data/RIVA_mask")           # mask nhân Cellpose-SAM (chỉ cần cho s03 --source cellpose)
STAINNET_CKPT = _p("RIVA_STAINNET", ROOT / "checkpoints/stainnet/StainNet-riva_cric_finetuned.pth")
UNI_DIR = _p("RIVA_UNI_DIR", ROOT / "checkpoints/uni")                         # chứa pytorch_model.bin
UNI2_DIR = _p("RIVA_UNI2_DIR", ROOT / "checkpoints/uni2-h")                    # UNI2-h (chỉ dùng cho s16 so sánh backbone)

WORK = _p("RIVA_WORK", ROOT / "preprocessed_data/pipeline_ver1")               # cache lớn (token, embedding, mô hình)
OUT = _p("RIVA_OUT", ROOT / "outputs/pipeline_ver1")                           # hình + bảng để quan sát kết quả
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

N_FOLDS = 5
MATCH_PX = 15            # ngưỡng ghép detection với điểm GT
CROP_SMALL = 100         # crop hẹp (nhân)
CROP_LARGE = 300         # crop rộng (ngữ cảnh)
VIT_IN = 224             # kích thước đưa vào ViT
GRID = 7                 # token được pool về GRID x GRID mỗi crop
EMB_DIM = 1024           # chiều UNI
RARE_THRESH = 1000       # nhãn có < RARE_THRESH tế bào thì cache đủ 8 biến thể ở giai đoạn 1
SEED = 0


def class_map():
    """{tên nhãn: id số} đọc từ annotation (NILM=0, ...)."""
    d = pd.read_csv(ANN_DIR / "train.csv")[["class_name", "class"]].drop_duplicates()
    return dict(zip(d.class_name, d["class"]))


CLASS2ID = class_map()
ID2CLASS = {v: k for k, v in CLASS2ID.items()}
NUM_CLASSES = len(CLASS2ID)
NILM_ID = CLASS2ID["NILM"]


def load_annotations():
    """Gộp train.csv + val.csv, thêm cột split ('train' / 'val')."""
    dfs = []
    for split in ("train", "val"):
        d = pd.read_csv(ANN_DIR / f"{split}.csv")
        d["split"] = split
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


_IMG_PATHS = None


def image_path(name):
    """Tìm đường dẫn ảnh theo tên file trong train/val/test."""
    global _IMG_PATHS
    if _IMG_PATHS is None:
        _IMG_PATHS = {p.name: p for s in ("train", "val", "test") for p in (IMG_DIR / s).glob("*.png")}
    return _IMG_PATHS[name]


def load_image(name):
    return np.asarray(Image.open(image_path(name)).convert("RGB"))
