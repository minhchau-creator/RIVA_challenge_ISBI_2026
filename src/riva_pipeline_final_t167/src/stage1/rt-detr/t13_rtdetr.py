"""TẦNG 1 · bước 3 — Detector phụ RT-DETR-X + P2 (stride 4), class-agnostic, Ultralytics.

  init     dựng rtdetr-x-p2.yaml, ánh xạ trọng số rtdetr-x.pt (COCO) sang cấu trúc mới -> <RIVA3_WORK>/det_runs/rtdetr_x_p2_init.pt
           (backbone + FPN tới P3 giữ nguyên chỉ số; PAN và decoder dời chỉ số; input_proj của decoder dời 1 mức vì thêm P2;
            các lớp mới cho P2 và đầu phân loại 1 lớp khởi tạo ngẫu nhiên)
  train    tắt MỌI augment mặc định của Ultralytics, chỉ giữ lật ngang + lật dọc
  predict  conf rất thấp, giữ mọi query; RT-DETR không dùng NMS (đầu ra 1-1 theo query) nên các tế bào sát nhau không bị xoá.
           Chỉ giữ tâm box -> <RIVA3_WORK>/raw_<name>.csv (image_filename, x, y, score) ở toạ độ HÌNH HỌC.

Chạy:  python src/stage1/rt-detr/t13_rtdetr.py init
       python -u src/stage1/rt-detr/t13_rtdetr.py train --epochs 150 --batch 8 --patience 40 --name rtdetr_x_p2
       python src/stage1/rt-detr/t13_rtdetr.py predict --name rtdetr_x_p2 --splits train val test final
"""
# THƯ VIỆN
import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from config import WORK, S, image_path, images_of

# Đường dẫn file kết quả.
HERE = Path(__file__).resolve().parent
RUNS = WORK / "det_runs"
INIT = RUNS / "rtdetr_x_p2_init.pt"
DATA_YAML = WORK / "det_yolo" / "data.yaml"

# Bảng đổi số thứ tự lớp mạng, vì mạng mới chèn thêm tầng P2.
# chỉ số lớp rtdetr-x.yaml -> rtdetr-x-p2.yaml (lớp <= 25 giữ nguyên)
REMAP = {26: 34, 27: 35, 28: 36, 29: 37, 30: 38, 31: 39, 32: 40}
# augment: chỉ lật ngang / lật dọc. Lý do tắt mosaic / translate / scale: chúng cắt box ở mép và làm dịch tâm nhãn.
# Chỉ lật ảnh khi train, tắt các kiểu biến đổi làm lệch tâm nhân.
AUG = dict(mosaic=0.0, close_mosaic=0, mixup=0.0, cutmix=0.0, copy_paste=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
           scale=0.0, translate=0.0, degrees=0.0, shear=0.0, perspective=0.0, bgr=0.0, fliplr=0.5, flipud=0.5)


# Đổi tên trọng số cũ sang đúng vị trí trong mạng mới.
def remap_key(k):
    p = k.split(".")
    if p[0] != "model" or not p[1].isdigit():
        return k
    i = int(p[1])
    if i in REMAP:
        p[1] = str(REMAP[i])
        if REMAP[i] == 40 and len(p) > 3 and p[2] == "input_proj" and p[3].isdigit():
            p[3] = str(int(p[3]) + 1)                       # mức 0 của decoder bây giờ là P2
    return ".".join(p)


# Lệnh 'init': dựng mạng và chép trọng số đã học trên COCO.
def init(a):
    from ultralytics import RTDETR
    model = RTDETR(str(HERE / "rtdetr-x-p2.yaml"))
    src = RTDETR(a.weights).model.state_dict()                 # tự tải rtdetr-x.pt nếu chưa có
    dst = model.model.state_dict()
    new = {remap_key(k): v for k, v in src.items()}
    ok = {k: v for k, v in new.items() if k in dst and dst[k].shape == v.shape}
    model.model.load_state_dict(ok, strict=False)
    n_ok = sum(v.numel() for v in ok.values()); n_all = sum(v.numel() for v in dst.values())
    print(f"chuyển {len(ok)}/{len(dst)} tensor ({100 * n_ok / n_all:.1f}% tham số) từ {a.weights}")
    miss = sorted({k.split(".")[1] for k in dst if k not in ok})
    print("lớp khởi tạo mới:", ", ".join(miss))
    RUNS.mkdir(parents=True, exist_ok=True)
    model.save(str(INIT))
    with torch.no_grad():                                     # kiểm tra forward ở 1024
        model.model.eval()
        out = model.model(torch.zeros(1, 3, a.check_size, a.check_size))
        y = out[0] if isinstance(out, (list, tuple)) else out
        print("forward", a.check_size, "->", tuple(y.shape))
    print("->", INIT)


# Lệnh 'train': huấn luyện detector.
def train(a):
    from ultralytics import RTDETR
    from ultralytics.cfg import DEFAULT_CFG_DICT
    aug = {k: v for k, v in AUG.items() if k in DEFAULT_CFG_DICT}  # bỏ khoá mà bản Ultralytics này không có
    RTDETR(a.ckpt or str(INIT)).train(
        data=a.data or str(DATA_YAML), epochs=a.epochs, imgsz=S, batch=a.batch, device=0, workers=a.workers,
        project=str(RUNS), name=a.name, exist_ok=True, seed=0, patience=a.patience, plots=True, fraction=a.fraction,
        optimizer=a.optimizer, lr0=a.lr0, lrf=a.lrf, warmup_epochs=a.warmup, amp=not a.no_amp, nbs=a.nbs, **aug)


# Lệnh 'predict': chạy trên ảnh, chỉ giữ tâm và điểm tin cậy.
def predict(a):
    from ultralytics import RTDETR
    model = RTDETR(a.ckpt or str(RUNS / a.name / "weights/best.pt"))
    if a.num_queries:                                     # query lấy top-k từ encoder (không học sẵn) -> tăng được lúc suy luận
        model.model.model[-1].num_queries = a.num_queries
    names = [n for s in a.splits for n in images_of(s)]
    rows = []
    for f in tqdm(names):
        r = model.predict(str(image_path(f)), imgsz=S, conf=a.conf, max_det=a.max_det, device=a.device, verbose=False)[0]
        xyxy = r.boxes.xyxy.cpu().double().numpy()
        sc = r.boxes.conf.cpu().double().numpy()
        cx = (xyxy[:, 0] + xyxy[:, 2]) / 2; cy = (xyxy[:, 1] + xyxy[:, 3]) / 2      # chỉ giữ tâm, bỏ w, h
        rows += [(f, x, y, s) for x, y, s in zip(cx, cy, sc)]
    df = pd.DataFrame(rows, columns=["image_filename", "x", "y", "score"])
    out = WORK / (a.out or f"raw_{a.name}.csv")
    df.to_csv(out, index=False, float_format="%.6f")
    print(f"{len(names)} ảnh, {len(df)} điểm ({len(df) / max(1, len(names)):.0f}/ảnh) -> {out}")


# Đọc tham số dòng lệnh và gọi đúng hàm init / train / predict.
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    i = sp.add_parser("init"); i.add_argument("--weights", default="rtdetr-x.pt"); i.add_argument("--check_size", type=int, default=S)
    t = sp.add_parser("train")
    t.add_argument("--ckpt", default=""); t.add_argument("--epochs", type=int, default=150)
    t.add_argument("--data", default="", help="data.yaml khác (ví dụ det_yolo_cp của t63); mặc định det_yolo"); t.add_argument("--batch", type=int, default=8)
    t.add_argument("--workers", type=int, default=8); t.add_argument("--patience", type=int, default=40); t.add_argument("--name", default="rtdetr_x_p2")
    t.add_argument("--fraction", type=float, default=1.0, help="<1 để chạy thử trên một phần dữ liệu")
    t.add_argument("--optimizer", default="AdamW", help="'auto' của Ultralytics chọn lr = 0.002, quá cao cho RT-DETR")
    t.add_argument("--lr0", type=float, default=1e-4); t.add_argument("--lrf", type=float, default=0.1); t.add_argument("--warmup", type=float, default=3.0)
    t.add_argument("--no_amp", action="store_true", help="tắt fp16 nếu loss vẫn ra NaN")
    t.add_argument("--nbs", type=int, default=16, help="batch danh nghĩa (cộng dồn gradient tới mức này); 16 như RT-DETR gốc")
    p = sp.add_parser("predict")
    p.add_argument("--ckpt", default=""); p.add_argument("--name", default="rtdetr_x_p2")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test", "final"])
    p.add_argument("--conf", type=float, default=0.001); p.add_argument("--max_det", type=int, default=500)
    p.add_argument("--device", default="0", help="'cpu' để chấm thử trong lúc GPU đang train")
    p.add_argument("--num_queries", type=int, default=0, help="số dự đoán tối đa / ảnh (0 = như lúc train, RT-DETR-X là 300)")
    p.add_argument("--out", default="", help="tên file ra (mặc định raw_<name>.csv)")
    a = ap.parse_args()
    {"init": init, "train": train, "predict": predict}[a.cmd](a)
