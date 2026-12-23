"""TẦNG 1 · bước 2 — Dựng dataset cho detector, nhãn ở toạ độ HÌNH HỌC (p = GT - b, xem config.py).
- Box nhãn thu nhỏ còn DET_BOX (mặc định 50 px), giữ nguyên tâm. Sát mép ảnh: thu nhỏ ĐỐI XỨNG (để tâm box vẫn đúng tâm tế bào).
- YOLO (cho RT-DETR, Ultralytics): 1 lớp 'cell'  -> <RIVA3_WORK>/det_yolo/{images,labels}/{train,val}, data.yaml
- COCO json (cho Co-DINO, mmdetection): 1 lớp 'cell' và 8 lớp Bethesda -> <RIVA3_WORK>/det_coco/{train,val}_{agnostic,8cls}.json
  (ảnh dùng chung thư mục symlink det_yolo/images/<split>)
- Train = tập train chính thức, val = tập val chính thức (dùng để chọn checkpoint và đo định vị).

Chạy:  python src/stage1/rt-detr/t12_det_data.py [--box 50]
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
def boxes(centers, box_size):
    """centers: (N, 2) toạ độ hình học -> (N, 4) x1, y1, x2, y2; thu nhỏ đối xứng ở mép để tâm không đổi."""
    center_x = centers[:, 0]
    center_y = centers[:, 1]

    # Nửa cạnh khung = số nhỏ nhất trong 5 số: nửa cạnh mong muốn và khoảng cách từ tâm tới 4 mép ảnh.
    wanted_half = np.full(len(centers), box_size / 2)
    distance_to_left = center_x
    distance_to_right = S - center_x
    distance_to_top = center_y
    distance_to_bottom = S - center_y
    half_size = np.minimum.reduce([wanted_half, distance_to_left, distance_to_right, distance_to_top, distance_to_bottom])

    # Khung không nhỏ hơn 4 x 4 px (tránh khung rỗng khi điểm nằm đúng trên mép).
    half_size = np.maximum(half_size, 2.0)

    x1 = center_x - half_size
    y1 = center_y - half_size
    x2 = center_x + half_size
    y2 = center_y + half_size
    return np.stack([x1, y1, x2, y2], axis=1)


# CHƯƠNG TRÌNH CHÍNH
if __name__ == "__main__":
    # KHỐI 1. Đọc tham số dòng lệnh.
    parser = argparse.ArgumentParser()
    parser.add_argument("--box", type=float, default=DET_BOX)
    args = parser.parse_args()

    # KHỐI 2. Đọc nhãn (train + val, có cột 'split') và tạo thư mục COCO.
    annotations = load_annotations()
    print(f"b = {label_bias()} (toạ độ hình học = nhãn - b), box = {args.box}")
    COCO.mkdir(parents=True, exist_ok=True)

    # KHỐI 3. Làm lần lượt cho tập train và tập val.
    for split, split_annotations in annotations.groupby("split"):
        (YOLO / "images" / split).mkdir(parents=True, exist_ok=True)
        (YOLO / "labels" / split).mkdir(parents=True, exist_ok=True)

        # Hai "cuốn sổ" COCO: 'agnostic' (mọi nhân cùng lớp 'cell') và '8cls' (8 lớp Bethesda).
        coco = {}
        for coco_kind in ("agnostic", "8cls"):
            coco[coco_kind] = dict(images=[], annotations=[])
        box_id = 0                                   # mã số của từng khung trong file COCO

        # KHỐI 4. Mỗi ảnh: tạo liên kết tới ảnh, đổi nhãn sang khung, ghi file nhãn YOLO và COCO.
        image_groups = sorted(split_annotations.groupby("image_filename"), key=lambda group: group[0])
        for image_id, (image_name, image_rows) in enumerate(image_groups):
            # 4a. Lối tắt (symlink) tới ảnh gốc, không chép ảnh.
            link_path = YOLO / "images" / split / image_name
            if not link_path.exists():
                os.symlink(image_path(image_name), link_path)

            # 4b. Dời điểm click về tâm nhân thật rồi tạo khung quanh mỗi tâm.
            click_points = image_rows[["x", "y"]].to_numpy()
            centers = to_geom(click_points)
            box_corners = boxes(centers, args.box)

            # 4c. Ghi nhãn YOLO: mỗi nhân một dòng "lớp tâm_x tâm_y rộng cao", chia cho S để về khoảng 0-1.
            yolo_lines = []
            for x1, y1, x2, y2 in box_corners:
                box_center_x = (x1 + x2) / 2 / S
                box_center_y = (y1 + y2) / 2 / S
                box_width = (x2 - x1) / S
                box_height = (y2 - y1) / S
                yolo_lines.append(f"0 {box_center_x:.7f} {box_center_y:.7f} {box_width:.7f} {box_height:.7f}")
            label_path = YOLO / "labels" / split / (image_name[:-4] + ".txt")
            label_path.write_text("\n".join(yolo_lines) + "\n")

            # 4d. Ghi COCO: thông tin ảnh vào cả hai cuốn sổ.
            for coco_kind in coco:
                coco[coco_kind]["images"].append(dict(id=image_id, file_name=image_name, width=S, height=S))

            # 4e. Ghi COCO: mỗi khung ghi hai lần, 'agnostic' luôn lớp 0 còn '8cls' dùng lớp thật.
            nucleus_classes = image_rows["class"].to_numpy()
            for (x1, y1, x2, y2), nucleus_class in zip(box_corners, nucleus_classes):
                coco_bbox = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]      # COCO: x, y, rộng, cao
                for coco_kind, category_id in (("agnostic", 0), ("8cls", int(nucleus_class))):
                    coco[coco_kind]["annotations"].append(dict(
                        id=box_id, image_id=image_id, category_id=category_id,
                        bbox=coco_bbox, area=coco_bbox[2] * coco_bbox[3], iscrowd=0))
                box_id += 1

        # KHỐI 5. Hết ảnh của tập này: thêm danh sách lớp và ghi file COCO.
        for coco_kind, class_names in (("agnostic", ["cell"]), ("8cls", CLASSES)):
            categories = []
            for class_id, class_name in enumerate(class_names):
                categories.append(dict(id=class_id, name=class_name))
            coco[coco_kind]["categories"] = categories
            (COCO / f"{split}_{coco_kind}.json").write_text(json.dumps(coco[coco_kind]))
        print(f"{split}: {split_annotations.image_filename.nunique()} ảnh, {len(split_annotations)} box")

    # KHỐI 6. Ghi file data.yaml mô tả bộ dữ liệu cho Ultralytics.
    (YOLO / "data.yaml").write_text(f"path: {YOLO}\ntrain: images/train\nval: images/val\nnames:\n  0: cell\n")
    print("->", YOLO / "data.yaml", "|", COCO)
