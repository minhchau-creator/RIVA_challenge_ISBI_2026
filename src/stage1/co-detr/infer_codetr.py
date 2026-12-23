"""Chạy Co-DETR top 1 (Co-DINO ViT-L, đội jht010312) trên danh sách ảnh -> CSV box THEO LỚP (toạ độ NHÃN, tâm box) để chuyển thành điểm tế bào.

ĐỂ CHẠY ĐƯỢC CẦN CÀI TRƯỚC (script stage1/co-detr/setup_top1.sh làm hết các bước này, chạy một lần):
  1. Môi trường conda riêng, Python 3.9 (tên mặc định 'codetr'), KHÔNG dùng env chính 'riva'.
  2. torch 1.11.0+cu113 và torchvision 0.12.0+cu113 (pip, từ https://download.pytorch.org/whl/torch_stable.html).
  3. mmcv-full 1.6.1 (pip, từ https://download.openmmlab.com/mmcv/dist/cu113/torch1.11/index.html).
  4. Các gói: timm==0.6.13 fairscale==0.4.13 numpy==1.23.0 pycocotools opencv-python-headless pandas scipy fvcore einops terminaltables matplotlib six "setuptools<70".
  5. Mã nguồn Co-DETR: git clone https://github.com/Sense-X/Co-DETR.git (KHÔNG pip install; dùng thẳng thư mục này, mmdet 2.x thuần Python).
  6. File cấu hình của đội top 1 (peter-fei/ISBI-RIVA) đặt vào Co-DETR/projects/configs/co_dino_vit/ (đúng chỗ vì _base_ là đường dẫn tương đối).
  7. Trọng số RIVA_Track_A_codetr_instance.pth của đội top 1 (đặt sẵn, không tải tự động).
Khi chạy: đứng trong thư mục Co-DETR để import được 'projects' và 'mmdet'. GPU RTX 50xx không chạy được torch 1.11 nên phải dùng CPU (rất chậm).
Lệnh thật được gọi trong experiments/run_top1_det.sh:
  cd $CODETR_HOME/Co-DETR && python -u <repo>/src/stage1/co-detr/infer_codetr.py --config <cfg> --ckpt <pth> --list top1_imgs.txt --out top1_raw.csv --splits val test final --device cuda:0 --max_per_img 300 --edge_fix
Bước sau: codetr_points.py (gộp box thành điểm tế bào), rồi eval_points.py (chấm riêng detector).
"""
# THƯ VIỆN
import argparse
import sys
import time

import numpy as np

sys.path.insert(0, ".")        # thư mục hiện tại (Co-DETR) vào đường dẫn import, để thấy 'projects' và 'mmdet'

CSV_HEADER = "image_filename,x,y,conf,class\n"
HALF_BOX = 50                  # nửa cạnh của box nhãn RIVA (box nhãn luôn 100 x 100 px)
EDGE_MARGIN = 5                # box cách mép ảnh dưới 5 px được coi là chạm mép


# Nạp mô hình Co-DETR.
def load_model(args):
    from mmdet.apis import init_detector
    import projects  # noqa: F401  (đăng ký CoDETR / co_dino_head; repo Co-DETR không được pip install)

    config = args.config
    if args.max_per_img:
        # Nâng số box tối đa mỗi ảnh của nhánh query (Co-DINO test_cfg[0]) để tăng recall điểm tế bào.
        from mmcv import Config
        config = Config.fromfile(args.config)
        test_cfg = config.model.test_cfg
        if isinstance(test_cfg, (list, tuple)):
            test_cfg = test_cfg[0]
        test_cfg["max_per_img"] = args.max_per_img
    return init_detector(config, args.ckpt, device=args.device)


# Đọc danh sách ảnh: mỗi dòng "split<TAB>tên ảnh<TAB>đường dẫn", chỉ giữ ảnh thuộc các tập được chọn.
def read_image_list(list_path, splits):
    images = []
    for line in open(list_path):
        if not line.strip():
            continue
        split, image_name, image_path = line.rstrip("\n").split("\t")
        if split in splits:
            images.append((image_name, image_path))
    return images


# Tâm box. Với box chạm mép ảnh (model học box COCO bị cắt mép) thì dựng lại tâm của box nhãn 100 px từ cạnh còn nguyên.
def box_center(x1, y1, x2, y2, image_size, edge_fix):
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    if edge_fix:
        if x1 < EDGE_MARGIN:                                        # chạm mép trái: cạnh phải còn nguyên
            center_x = x2 - HALF_BOX
        elif x2 > image_size - EDGE_MARGIN:                         # chạm mép phải: cạnh trái còn nguyên
            center_x = x1 + HALF_BOX
        if y1 < EDGE_MARGIN:                                        # chạm mép trên
            center_y = y2 - HALF_BOX
        elif y2 > image_size - EDGE_MARGIN:                         # chạm mép dưới
            center_y = y1 + HALF_BOX
    return center_x, center_y


# Chạy Co-DETR trên danh sách ảnh.
def main(args):
    from mmdet.apis import inference_detector

    # KHỐI 1. Nạp mô hình và đọc danh sách ảnh.
    model = load_model(args)
    images = read_image_list(args.list, args.splits)

    # KHỐI 2. Mở file kết quả, ghi dòng tiêu đề.
    out_file = open(args.out, "w")
    out_file.write(CSV_HEADER)
    start_time = time.time()
    boxes_per_class = {}

    # KHỐI 3. Mỗi ảnh: lấy khung của 8 lớp, đổi thành tâm, ghi CSV.
    for index, (image_name, image_path) in enumerate(images):
        result = inference_detector(model, image_path)
        if isinstance(result, tuple):                               # mô hình có nhánh mask nên trả (box, mask): chỉ lấy box
            result = result[0]

        # result[c] = mảng (số box, 5) của lớp c, mỗi hàng là [x1, y1, x2, y2, điểm].
        for class_id, class_boxes in enumerate(result):
            class_boxes = np.asarray(class_boxes)
            if len(class_boxes) == 0:
                continue
            class_boxes = class_boxes[class_boxes[:, 4] >= args.min_conf]       # bỏ box điểm quá thấp
            class_boxes = class_boxes[: args.per_class]                         # giữ tối đa --per_class box mỗi lớp
            boxes_per_class[class_id] = boxes_per_class.get(class_id, 0) + len(class_boxes)

            for x1, y1, x2, y2, score in class_boxes:
                center_x, center_y = box_center(x1, y1, x2, y2, args.img, args.edge_fix)
                out_file.write(f"{image_name},{center_x:.3f},{center_y:.3f},{score:.6f},{class_id}\n")

        if (index + 1) % 20 == 0 or index + 1 == len(images):
            minutes = (time.time() - start_time) / 60
            print(f"[codetr] {index + 1}/{len(images)} ảnh | {minutes:.1f} phút", flush=True)

    out_file.close()
    print(f"-> {args.out} | số box theo chỉ số lớp: {dict(sorted(boxes_per_class.items()))}", flush=True)


# Đọc tham số dòng lệnh.
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="file cấu hình Co-DETR top 1, trong Co-DETR/projects/configs/co_dino_vit/")
    parser.add_argument("--ckpt", required=True, help="RIVA_Track_A_codetr_instance.pth")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--list", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--splits", nargs="+", default=["val"])
    parser.add_argument("--min_conf", type=float, default=0.001)
    parser.add_argument("--per_class", type=int, default=300)
    parser.add_argument("--max_per_img", type=int, default=0, help="ghi đè test_cfg max_per_img của nhánh query (0 = giữ config)")
    parser.add_argument("--edge_fix", action="store_true", help="dựng lại tâm cho box chạm mép ảnh (cách của đội hạng 1, model học box COCO bị cắt mép)")
    parser.add_argument("--img", type=int, default=1024)
    main(parser.parse_args())
