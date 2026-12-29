"""Cấu hình chung của riva_pipeline_3 (tầng 1: định vị tâm tế bào).
Mọi đường dẫn đổi được bằng biến môi trường (giống ver1) để chạy trên server.

QUY ƯỚC TOẠ ĐỘ (quan trọng):
- 'Toạ độ nhãn' = toạ độ trong annotation / file nộp (float, không làm tròn).
- 'Toạ độ hình học' p = toạ độ nhãn - LABEL_BIAS. Đây là hệ toạ độ liên tục chuẩn: pixel (i, j) có tâm tại (i + 0.5, j + 0.5),
  ảnh phủ [0, 1024). Trong hệ này lật/xoay là CHÍNH XÁC: lật ngang x' = 1024 - x, xoay 90° ngược chiều kim đồng hồ (x, y) -> (y, 1024 - x).
- LABEL_BIAS = độ lệch trung bình (GT - tâm khối nhân CellposeSAM), đo bằng t10_label_bias.py. Nhãn lệch có hệ thống khỏi tâm hình học
  (do quy ước lưới Label Studio và/hoặc thói quen click); nếu lật ảnh mà không bỏ độ lệch này thì nhãn sau lật lệch 2·|b|.
  Với b = -0.5·1024/1572 ở cả 2 trục, cách làm này tương đương công thức x' = (1024 - 1024/1572) - x.
- Mọi bước bên trong (detector, refiner, crop, TTA) làm việc trong toạ độ hình học; chỉ đổi về toạ độ nhãn khi so với GT hoặc ghi file.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def _p(env, default):
    return Path(os.environ.get(env, default)).expanduser()


IMG_DIR = _p("RIVA_IMG_DIR", ROOT / "data/riva_preliminar/images")              # train / val / test
FINAL_IMG_DIR = _p("RIVA_FINAL_IMG_DIR", ROOT / "data/riva_final_evaluation/test")
ANN_DIR = _p("RIVA_ANN_DIR", ROOT / "data/riva_preliminar/annotations")         # train.csv, val.csv
MASK_DIR = _p("RIVA_MASK_DIR", ROOT / "data/preprocessed_data/RIVA_mask")       # <split>/<ảnh>.npz, khoá 'mask' (instance id, 0 = nền)
WORK = _p("RIVA3_WORK", ROOT / "data/preprocessed_data/pipeline_3")             # dataset detector, checkpoint, csv trung gian
OUT = _p("RIVA3_OUT", ROOT / "outputs/pipeline_3")                              # bảng / hình để quan sát
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

S = 1024                  # kích thước ảnh
CLASSES = ["NILM", "ENDO", "INFL", "ASCUS", "LSIL", "HSIL", "ASCH", "SCC"]   # id = vị trí (khớp cột 'class' của annotation)
N_FOLDS = 5
SEED = 0
MATCH_PX = 15.0           # ngưỡng ghép một-một detection <-> GT
EVAL_BOX = 100.0          # box cố định của bộ chấm
DET_BOX = 50.0            # box nhãn thu nhỏ khi train detector (giữ tâm)
FUSE_PX = 12.0            # bán kính gộp 2 detector
REFINE_CROP = 128         # crop của bộ hiệu chỉnh tâm
REFINE_MAX_SHIFT = 20.0   # dịch quá mức này -> giữ tâm cũ
NUC_START_PX = 10.0       # tâm detector cách tâm khối nhân <= mức này (và nằm trong mask hợp lệ) -> xuất phát từ tâm khối nhân

BIAS_FILE = WORK / "label_bias.json"

# ---------------- tầng 2–5 ----------------
UNI2_DIR = _p("RIVA_UNI2_DIR", ROOT / "checkpoints/uni2-h")                    # pytorch_model.bin của UNI2-h
STAINNET_CKPT = _p("RIVA_STAINNET", ROOT / "checkpoints/stainnet/StainNet-riva_cric_finetuned.pth")
METRICS_DIR = _p("RIVA_METRICS_DIR", ROOT / "riva_metrics")                    # bộ chấm chính thức
CROP_NUC, CROP_CELL, CROP_CTX = 64, 128, 256   # crop nhân (Q) / tế bào (K, V + CLS) / ngữ cảnh (K, V)
VIT_IN = 224              # mọi crop được resize về 224 bằng MỘT hàm duy nhất (features.to224)
GRID = 7                  # token patch của UNI2-h (16 x 16) được pool về GRID x GRID mỗi crop
RARE_THRESH = 1000        # nhãn có < RARE_THRESH tế bào trong train -> cache đủ 8 biến thể lật/xoay ở tầng 2
NILM_ID = CLASSES.index("NILM")
BG_ID = len(CLASSES)      # lớp thứ 9 "không nhãn" ở tầng 3 (detection không khớp GT)
NILM_KEEP = 0.25          # tầng 4: chỉ giữ 25 % nút NILM trong loss; suy luận cộng log(1 / NILM_KEEP) vào logit NILM
ORD_ANCHORS = {"NILM": 0.0, "ENDO": 0.05, "INFL": 0.25, "ASCUS": 0.60, "LSIL": 0.85, "ASCH": 0.90, "HSIL": 0.95, "SCC": 1.00}
ORD_TARGET = np.array([ORD_ANCHORS[c] for c in CLASSES], np.float32)   # theo id lớp
MAX_DET_PER_CLASS = 100   # bộ chấm (torchmetrics / COCO) chỉ tính 100 dự đoán điểm cao nhất mỗi (ảnh, lớp)


def label_bias():
    """(bx, by) đo bởi t10_label_bias.py; chưa đo thì (0, 0). Có thể ép bằng biến môi trường RIVA3_BIAS="bx,by"."""
    if os.environ.get("RIVA3_BIAS"):
        return tuple(float(v) for v in os.environ["RIVA3_BIAS"].split(","))
    if BIAS_FILE.exists():
        d = json.loads(BIAS_FILE.read_text())
        return float(d["bx"]), float(d["by"])
    return 0.0, 0.0


def to_geom(xy):
    """Toạ độ nhãn -> toạ độ hình học. xy: (N, 2)."""
    return np.asarray(xy, np.float64) - np.array(label_bias())


def to_label(xy):
    """Toạ độ hình học -> toạ độ nhãn (dùng khi so GT / ghi file nộp)."""
    return np.asarray(xy, np.float64) + np.array(label_bias())


def slide_of(name):
    """'LSIL_45_3.png' -> 'LSIL_45': các ảnh cùng slide rất giống nhau, nên fold chia theo slide."""
    return name.rsplit("_", 1)[0]


def load_annotations():
    """train.csv + val.csv, thêm cột split."""
    dfs = []
    for split in ("train", "val"):
        d = pd.read_csv(ANN_DIR / f"{split}.csv")
        d["split"] = split
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


_IMG_PATHS = None


def image_path(name):
    global _IMG_PATHS
    if _IMG_PATHS is None:
        _IMG_PATHS = {p.name: p for s in ("train", "val", "test") for p in (IMG_DIR / s).glob("*.png")}
        if FINAL_IMG_DIR.exists():
            _IMG_PATHS.update({p.name: p for p in FINAL_IMG_DIR.glob("*.png")})
        _IMG_PATHS.update({p.name: p for p in (WORK / "ext_images").glob("*.jpg")})   # ảnh ngoài (CRIC, APC) đã co giãn, t20
    return _IMG_PATHS[name]


def images_of(split):
    """Tên ảnh của một split: train / val / test (preliminar) / final."""
    d = FINAL_IMG_DIR if split == "final" else IMG_DIR / split
    return sorted(p.name for p in d.glob("*.png"))


def load_image(name):
    return np.asarray(Image.open(image_path(name)).convert("RGB"))


_MASK_PATHS = None


def mask_path(name):
    """Mask nhân CellposeSAM của ảnh (tìm trong mọi thư mục con của MASK_DIR: train, val, test_prelim, test_final)."""
    global _MASK_PATHS
    if _MASK_PATHS is None:
        _MASK_PATHS = {p.stem: p for p in MASK_DIR.glob("*/*.npz")}
    return _MASK_PATHS.get(Path(name).stem)


def load_mask(name):
    p = mask_path(name)
    return None if p is None else np.load(p)["mask"]
