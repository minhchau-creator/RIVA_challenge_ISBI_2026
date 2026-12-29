"""TẦNG 1 · bước 2 — Dựng dataset cho detector, nhãn ở toạ độ HÌNH HỌC (p = GT - b, xem config.py).
- Box nhãn thu nhỏ còn DET_BOX (mặc định 50 px), giữ nguyên tâm. Sát mép ảnh: thu nhỏ ĐỐI XỨNG (để tâm box vẫn đúng tâm tế bào).
- YOLO (cho RT-DETR, Ultralytics): 1 lớp 'cell'  -> <RIVA3_WORK>/det_yolo/{images,labels}/{train,val}, data.yaml
- COCO json (cho Co-DINO, mmdetection): 1 lớp 'cell' và 8 lớp Bethesda -> <RIVA3_WORK>/det_coco/{train,val}_{agnostic,8cls}.json
  (ảnh dùng chung thư mục symlink det_yolo/images/<split>)
- Train = tập train chính thức, val = tập val chính thức (dùng để chọn checkpoint và đo định vị).

Chạy:  python src/stage1/rt-detr/t12_detect_data.py [--box 50]
"""
# THƯ VIỆN
import argparse
import json
import os

import numpy as np

from config import WORK, S, DET_BOX, CLASSES, load_annotations, image_path, to_geom, label_bias

# Nơi ghi 2 định dạng dữ liệu: YOLO (cho RT-DETR) và COCO (cho Co-DINO).
YOLO = WORK / "det_yolo"
COCO = WORK / "det_coco"


# Từ tâm nhân tạo khung vuông nhỏ; sát mép thì thu khung lại để tâm không bị lệch.
def boxes(p, box):
    """p: (N, 2) toạ độ hình học -> (N, 4) x1, y1, x2, y2; thu nhỏ đối xứng ở mép để tâm không đổi."""
    half = np.minimum.reduce([np.full(len(p), box / 2), p[:, 0], S - p[:, 0], p[:, 1], S - p[:, 1]])
    half = np.maximum(half, 2.0)
    return np.stack([p[:, 0] - half, p[:, 1] - half, p[:, 0] + half, p[:, 1] + half], 1)


# CHƯƠNG TRÌNH CHÍNH
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--box", type=float, default=DET_BOX)
    a = ap.parse_args()
    ann = load_annotations()
    print(f"b = {label_bias()} (toạ độ hình học = nhãn - b), box = {a.box}")
    COCO.mkdir(parents=True, exist_ok=True)
    # Làm lần lượt cho tập train và val.
    for split, g_split in ann.groupby("split"):
        (YOLO / "images" / split).mkdir(parents=True, exist_ok=True)
        (YOLO / "labels" / split).mkdir(parents=True, exist_ok=True)
        coco = {k: dict(images=[], annotations=[]) for k in ("agnostic", "8cls")}
        aid = 0
        # Mỗi ảnh: tạo liên kết tới ảnh, đổi nhãn sang khung, ghi file nhãn.
        for iid, (fname, g) in enumerate(sorted(g_split.groupby("image_filename"), key=lambda t: t[0])):
            link = YOLO / "images" / split / fname
            if not link.exists():
                os.symlink(image_path(fname), link)
            p = to_geom(g[["x", "y"]].to_numpy())
            b = boxes(p, a.box)
            lines = [f"0 {(x1 + x2) / 2 / S:.7f} {(y1 + y2) / 2 / S:.7f} {(x2 - x1) / S:.7f} {(y2 - y1) / S:.7f}" for x1, y1, x2, y2 in b]
            (YOLO / "labels" / split / (fname[:-4] + ".txt")).write_text("\n".join(lines) + "\n")
            for k in coco:
                coco[k]["images"].append(dict(id=iid, file_name=fname, width=S, height=S))
            for (x1, y1, x2, y2), c in zip(b, g["class"].to_numpy()):
                bb = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
                for k, cat in (("agnostic", 0), ("8cls", int(c))):
                    coco[k]["annotations"].append(dict(id=aid, image_id=iid, category_id=cat, bbox=bb, area=bb[2] * bb[3], iscrowd=0))
                aid += 1
        for k, names in (("agnostic", ["cell"]), ("8cls", CLASSES)):
            coco[k]["categories"] = [dict(id=i, name=n) for i, n in enumerate(names)]
            (COCO / f"{split}_{k}.json").write_text(json.dumps(coco[k]))
        print(f"{split}: {g_split.image_filename.nunique()} ảnh, {len(g_split)} box")
    # Ghi file data.yaml mô tả bộ dữ liệu.
    (YOLO / "data.yaml").write_text(f"path: {YOLO}\ntrain: images/train\nval: images/val\nnames:\n  0: cell\n")
    print("->", YOLO / "data.yaml", "|", COCO)
