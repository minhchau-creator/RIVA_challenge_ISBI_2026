"""TẦNG 1 · bước 3 — Detector phụ RT-DETR-X + P2 (stride 4), class-agnostic, Ultralytics.

  init     dựng rtdetr-x-p2.yaml, ánh xạ trọng số rtdetr-x.pt (COCO) sang cấu trúc mới -> <RIVA3_WORK>/det_runs/rtdetr_x_p2_init.pt
           (backbone + FPN tới P3 giữ nguyên chỉ số; PAN và decoder dời chỉ số; input_proj của decoder dời 1 mức vì thêm P2;
            các lớp mới cho P2 và đầu phân loại 1 lớp khởi tạo ngẫu nhiên)
  train    tắt MỌI augment mặc định của Ultralytics, chỉ giữ lật ngang + lật dọc
  predict  conf rất thấp, giữ mọi query; RT-DETR không dùng NMS (đầu ra 1-1 theo query) nên các tế bào sát nhau không bị xoá.
           Chỉ giữ tâm box -> <RIVA3_WORK>/raw_<name>.csv (image_filename, x, y, score) ở toạ độ HÌNH HỌC.
  filter   bỏ điểm có score < --min_score (0,001), đổi tên cột score thành det_score
           -> <RIVA3_WORK>/fused.csv (image_filename, x, y, det_score): đầu vào của t18 (ghép nhãn -> nodes.csv).
           Chỉ có một detector nên không có gì để gộp, mọi điểm còn lại được giữ nguyên.

Chạy:  python src/stage1/rt-detr/t13_rtdetr.py init
       python -u src/stage1/rt-detr/t13_rtdetr.py train --epochs 150 --batch 8 --patience 40 --name rtdetr_x_p2
       python src/stage1/rt-detr/t13_rtdetr.py predict --name rtdetr_x_p2 --splits train val test final
       python src/stage1/rt-detr/t13_rtdetr.py filter --name rtdetr_x_p2
"""
# THƯ VIỆN
import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from config import WORK, S, image_path, images_of

# Đường dẫn file kết quả.
HERE = Path(__file__).resolve().parent
RUNS = WORK / "det_runs"                       # thư mục chứa kết quả train: WORK/det_runs
INIT = RUNS / "rtdetr_x_p2_init.pt"            # file trọng số khởi tạo
DATA_YAML = WORK / "det_yolo" / "data.yaml"    # file mô tả dữ liệu do t12 tạo

# Bảng đổi số thứ tự lớp của mạng: mạng mới chèn thêm các lớp P2 nên lớp 26-32 cũ bị đẩy lên thành 34-40.
REMAP = {26: 34, 27: 35, 28: 36, 29: 37, 30: 38, 31: 39, 32: 40}

# Augment: chỉ lật ngang / lật dọc. Tắt mosaic / translate / scale / xoay... vì chúng làm dịch tâm nhãn hoặc cắt box ở mép.
AUG = dict(mosaic=0.0, close_mosaic=0, mixup=0.0, cutmix=0.0,
           copy_paste=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
           scale=0.0, translate=0.0, degrees=0.0, shear=0.0,
           perspective=0.0, bgr=0.0, fliplr=0.5, flipud=0.5)


# Đổi tên trọng số cũ sang đúng vị trí trong mạng mới.
def remap_key(key):
    """key: tên một tensor trong file COCO, ví dụ 'model.30.cv1.conv.weight' -> tên trong mạng mới 'model.38.cv1.conv.weight'."""
    parts = key.split(".")                                   # ["model", "30", "cv1", "conv", "weight"]

    # Không phải tên dạng 'model.<số lớp>...' thì giữ nguyên.
    if parts[0] != "model" or not parts[1].isdigit():
        return key

    layer_index = int(parts[1])                              # 30
    if layer_index in REMAP:
        new_layer_index = REMAP[layer_index]
        parts[1] = str(new_layer_index)                      # 30 -> 38

        # Lớp 40 là decoder. Decoder có danh sách input_proj, mỗi mức ảnh một phần tử.
        # Thêm P2 làm mức 0 nên các mức cũ lùi 1: input_proj.0 -> input_proj.1, ...
        is_decoder_input_proj = (new_layer_index == 40 and len(parts) > 3
                                 and parts[2] == "input_proj" and parts[3].isdigit())
        if is_decoder_input_proj:
            parts[3] = str(int(parts[3]) + 1)
    return ".".join(parts)


# Lệnh 'init': dựng mạng và chép trọng số đã học trên COCO.
def init(a):
    from ultralytics import RTDETR

    # Mạng mới (có P2) và trọng số cũ (COCO, không có P2).
    new_model = RTDETR(str(HERE / "rtdetr-x-p2.yaml"))
    coco_weights = RTDETR(a.weights).model.state_dict()      # tự tải rtdetr-x.pt nếu chưa có
    new_weights = new_model.model.state_dict()

    # Đổi tên trọng số COCO sang tên trong mạng mới.
    renamed_weights = {}
    for key, tensor in coco_weights.items():
        renamed_weights[remap_key(key)] = tensor

    # Chỉ chép những tensor có tên và kích thước khớp (đầu phân loại COCO 80 lớp khác mạng mới 1 lớp nên bị bỏ).
    copied_weights = {}
    for key, tensor in renamed_weights.items():
        if key in new_weights and new_weights[key].shape == tensor.shape:
            copied_weights[key] = tensor
    new_model.model.load_state_dict(copied_weights, strict=False)

    # Báo cáo: bao nhiêu tham số được chép, lớp nào phải khởi tạo ngẫu nhiên.
    copied_count = sum(tensor.numel() for tensor in copied_weights.values())
    total_count = sum(tensor.numel() for tensor in new_weights.values())
    print(f"chuyển {len(copied_weights)}/{len(new_weights)} tensor ({100 * copied_count / total_count:.1f}% tham số) từ {a.weights}")
    new_layers = set()
    for key in new_weights:
        if key not in copied_weights:
            new_layers.add(key.split(".")[1])
    print("lớp khởi tạo mới:", ", ".join(sorted(new_layers)))

    RUNS.mkdir(parents=True, exist_ok=True)
    new_model.save(str(INIT))
    print("->", INIT)


# Lệnh 'train': huấn luyện detector.
def train(a):
    from ultralytics import RTDETR
    from ultralytics.cfg import DEFAULT_CFG_DICT

    # Bỏ những khoá augment mà bản Ultralytics đang dùng không có.
    augment = {}
    for key, value in AUG.items():
        if key in DEFAULT_CFG_DICT:
            augment[key] = value

    # imgsz = 1024: train ở kích thước gốc, không thu nhỏ.
    # epochs = 150, patience = 40: tối đa 150 vòng; 40 vòng liền không tốt hơn trên val thì dừng.
    # batch = 8, nbs = 16: mỗi lần đưa 8 ảnh, cộng dồn gradient đủ 16 ảnh mới cập nhật trọng số.
    # optimizer = AdamW, lr0 = 1e-4, lrf = 0.1, warmup_epochs = 3: lr khởi đầu, lr cuối = lr0 * lrf, số vòng khởi động.
    # best.pt là checkpoint tốt nhất trên tập val.
    model = RTDETR(a.ckpt or str(INIT))
    model.train(
        data=a.data or str(DATA_YAML), epochs=a.epochs, imgsz=S, batch=a.batch, device=0, workers=a.workers,
        project=str(RUNS), name=a.name, exist_ok=True, seed=0, patience=a.patience, plots=True, fraction=a.fraction,
        optimizer=a.optimizer, lr0=a.lr0, lrf=a.lrf, warmup_epochs=a.warmup, amp=not a.no_amp, nbs=a.nbs, **augment)


# Lệnh 'predict': chạy trên ảnh, chỉ giữ tâm và điểm tin cậy.
def predict(a):
    from ultralytics import RTDETR
    model = RTDETR(a.ckpt or str(RUNS / a.name / "weights/best.pt"))

    # Đặt số query của decoder. model.model.model[-1] = RTDETR -> mạng -> danh sách lớp -> lớp cuối (decoder).
    # Query lấy top-k từ encoder (không học sẵn) nên tăng được lúc suy luận. 0 = giữ như lúc train.
    if a.num_queries:
        model.model.model[-1].num_queries = a.num_queries

    # Gộp tên ảnh của mọi tập cần chạy vào một danh sách.
    image_names = []
    for split_name in a.splits:
        for image_name in images_of(split_name):
            image_names.append(image_name)

    # Chạy từng ảnh, mỗi điểm phát hiện thành một dòng (tên ảnh, x, y, score).
    rows = []
    for image_name in tqdm(image_names):
        result = model.predict(str(image_path(image_name)), imgsz=S, conf=a.conf, max_det=a.max_det,
                               device=a.device, verbose=False)[0]
        boxes_xyxy = result.boxes.xyxy.cpu().double().numpy()
        scores = result.boxes.conf.cpu().double().numpy()
        center_x = (boxes_xyxy[:, 0] + boxes_xyxy[:, 2]) / 2        # chỉ giữ tâm, bỏ rộng và cao
        center_y = (boxes_xyxy[:, 1] + boxes_xyxy[:, 3]) / 2
        for x, y, score in zip(center_x, center_y, scores):
            rows.append((image_name, x, y, score))

    # Ghi file CSV.
    df = pd.DataFrame(rows, columns=["image_filename", "x", "y", "score"])
    out = WORK / (a.out or f"raw_{a.name}.csv")
    df.to_csv(out, index=False, float_format="%.6f")
    points_per_image = len(df) / max(1, len(image_names))
    print(f"{len(image_names)} ảnh, {len(df)} điểm ({points_per_image:.0f}/ảnh) -> {out}")


# Lệnh 'filter': bỏ điểm có score thấp trong raw_<name>.csv, đổi tên cột score thành det_score, ghi fused.csv.
def filter_points(a):
    points = pd.read_csv(WORK / f"raw_{a.name}.csv")[["image_filename", "x", "y", "score"]]
    print(f"{a.name}: {len(points)} điểm, {points.image_filename.nunique()} ảnh")

    # Bỏ các nhân tế bào có điểm det_score quá yếu 
    points = points[points.score >= a.min_score]
    points = points.rename(columns={"score": "det_score"})

    out = WORK / a.out
    points.to_csv(out, index=False, float_format="%.6f")
    points_per_image = len(points) / max(1, points.image_filename.nunique())
    print(f"-> {out}: {len(points)} điểm ({points_per_image:.0f}/ảnh)")


# Đọc tham số dòng lệnh và gọi đúng hàm init / train / predict / filter.
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    # Tham số của lệnh 'init'.
    init_parser = subparsers.add_parser("init")
    init_parser.add_argument("--weights", default="rtdetr-x.pt")

    # Tham số của lệnh 'train'.
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--ckpt", default="")
    train_parser.add_argument("--epochs", type=int, default=150)
    train_parser.add_argument("--data", default="", help="data.yaml khác (ví dụ det_yolo_cp của t63); mặc định det_yolo")
    train_parser.add_argument("--batch", type=int, default=8)
    train_parser.add_argument("--workers", type=int, default=8)
    train_parser.add_argument("--patience", type=int, default=40)
    train_parser.add_argument("--name", default="rtdetr_x_p2")
    train_parser.add_argument("--fraction", type=float, default=1.0, help="<1 để chạy thử trên một phần dữ liệu")
    train_parser.add_argument("--optimizer", default="AdamW", help="'auto' của Ultralytics chọn lr = 0.002, quá cao cho RT-DETR")
    train_parser.add_argument("--lr0", type=float, default=1e-4)
    train_parser.add_argument("--lrf", type=float, default=0.1)
    train_parser.add_argument("--warmup", type=float, default=3.0)
    train_parser.add_argument("--no_amp", action="store_true", help="tắt fp16 nếu loss vẫn ra NaN")
    train_parser.add_argument("--nbs", type=int, default=16, help="batch danh nghĩa (cộng dồn gradient tới mức này); 16 như RT-DETR gốc")

    # Tham số của lệnh 'predict'.
    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("--ckpt", default="")
    predict_parser.add_argument("--name", default="rtdetr_x_p2")
    predict_parser.add_argument("--splits", nargs="+", default=["train", "val", "test", "final"])
    predict_parser.add_argument("--conf", type=float, default=0.001)
    predict_parser.add_argument("--max_det", type=int, default=500)
    predict_parser.add_argument("--device", default="0", help="'cpu' để chấm thử trong lúc GPU đang train")
    predict_parser.add_argument("--num_queries", type=int, default=0, help="số dự đoán tối đa / ảnh (0 = như lúc train, theo rtdetr-x-p2.yaml là 500)")
    predict_parser.add_argument("--out", default="", help="tên file ra (mặc định raw_<name>.csv)")

    # Tham số của lệnh 'filter'.
    filter_parser = subparsers.add_parser("filter")
    filter_parser.add_argument("--name", default="rtdetr_x_p2", help="đọc raw_<name>.csv")
    filter_parser.add_argument("--min_score", type=float, default=0.001)
    filter_parser.add_argument("--out", default="fused.csv")

    args = parser.parse_args()
    commands = {"init": init, "train": train, "predict": predict, "filter": filter_points}
    commands[args.cmd](args)
