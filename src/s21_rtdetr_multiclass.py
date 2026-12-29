"""BLOCK 21 — RT-DETR ĐẦU CUỐI 8 NHÃN (một mô hình vừa định vị vừa phân loại): mốc 'kiến trúc mới' cho Track A để so với pipeline hai giai đoạn.
Nhãn: hộp 100x100 quanh tâm, class = id nhãn Bethesda (0..7, cùng id với annotation). Ở sát rìa ảnh hộp thu nhỏ đối xứng để tâm vẫn đúng (như s02).
predict xuất file đúng định dạng nộp Track A (image_filename,x,y,width,height,conf,class) cho val (và chấm luôn bằng bộ chấm chính thức) hoặc cho thư mục ảnh bất kỳ (test).

Chạy:  python src/s21_rtdetr_multiclass.py prepare
       python -u src/s21_rtdetr_multiclass.py train --epochs 100 --imgsz 1024 --batch 16 --patience 40 --name rtdetr8
       python -u src/s21_rtdetr_multiclass.py predict --name rtdetr8 --splits val --box_size 100 101.5     (chấm mAP chính thức trên val)
       python -u src/s21_rtdetr_multiclass.py predict --name rtdetr8 --dir <thư mục ảnh test> --box_size 101.5     (xuất file nộp)
Kết quả: <RIVA_WORK>/detector8_runs/<name>/weights/best.pt, <RIVA_OUT>/s21_rtdetr8/<name>_<split>_pred.csv
Lưu ý: DETR chỉ xuất một nhãn cho mỗi query nên không có nhãn ứng viên phụ như pipeline hai giai đoạn của ta.
"""
import argparse
import os
from pathlib import Path
import pandas as pd
from tqdm import tqdm

from config import WORK, OUT, IMG_DIR, ID2CLASS, NUM_CLASSES, load_annotations, image_path

DATA = WORK / "detector8_data"
RUNS = WORK / "detector8_runs"
S = 1024
CROP = 100


def prepare():
    ann = load_annotations()
    for split, g in ann.groupby("split"):
        (DATA / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATA / "labels" / split).mkdir(parents=True, exist_ok=True)
        for fname, rows in g.groupby("image_filename"):
            link = DATA / "images" / split / fname
            if not link.exists():
                os.symlink(image_path(fname), link)
            lines = []
            for x, y, c in zip(rows["x"], rows["y"], rows["class"]):
                half = max(min(CROP / 2, x, S - x, y, S - y), 8.0)           # giữ nguyên tâm khi sát rìa
                lines.append(f"{int(c)} {x / S:.6f} {y / S:.6f} {2 * half / S:.6f} {2 * half / S:.6f}")
            (DATA / "labels" / split / (fname[:-4] + ".txt")).write_text("\n".join(lines) + "\n")
    names = "\n".join(f"  {c}: {ID2CLASS[c]}" for c in range(NUM_CLASSES))
    (DATA / "data.yaml").write_text(f"path: {DATA}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")
    print("Đã dựng dataset YOLO 8 lớp tại", DATA, "|", ann.groupby("split").image_filename.nunique().to_dict(), "ảnh,", len(ann), "hộp")


def train(a):
    from ultralytics import RTDETR
    RTDETR(a.weights).train(data=str(DATA / "data.yaml"), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=0, workers=a.workers,
                            project=str(RUNS), name=a.name, exist_ok=True, fraction=a.fraction, seed=0, patience=a.patience, plots=True)


def predict_df(model, paths, imgsz, conf, max_det, box_size):
    rows = []
    for p in tqdm(paths):
        r = model.predict(str(p), imgsz=imgsz, conf=conf, max_det=max_det, device=0, verbose=False)[0]
        xywh = r.boxes.xywh.cpu().numpy(); sc = r.boxes.conf.cpu().numpy(); cl = r.boxes.cls.cpu().numpy().astype(int)
        for (x, y, _, _), s_, c in zip(xywh, sc, cl):
            rows.append((Path(p).name, float(x), float(y), box_size, box_size, float(s_), int(c)))
    return pd.DataFrame(rows, columns=["image_filename", "x", "y", "width", "height", "conf", "class"])


def predict(a):
    from ultralytics import RTDETR
    from s17_challenge_metric import official, load_gt, restrict_gt
    model = RTDETR(a.ckpt or str(RUNS / a.name / "weights/best.pt"))
    d = OUT / "s21_rtdetr8"; d.mkdir(parents=True, exist_ok=True)
    jobs = []                                                            # (tên nhóm, danh sách ảnh, split để lấy GT hoặc None)
    for s in a.splits:
        jobs.append((s, sorted((IMG_DIR / s).glob("*.png")), s if s in ("train", "val") else None))
    if a.dir:
        jobs.append((Path(a.dir).name, sorted(Path(a.dir).expanduser().glob("*.png")), None))
    for name, paths, gt_split in jobs:
        if a.limit:
            paths = paths[:a.limit]
        raw = predict_df(model, paths, a.imgsz, a.conf, a.max_det, 100.0)
        print(f"\n[{name}] {len(paths)} ảnh, {len(raw)} dự đoán ({len(raw) / max(1, len(paths)):.0f}/ảnh)")
        for bs in a.box_size:
            sub = raw.assign(width=bs, height=bs)
            out = d / f"{a.name}_{name}_box{bs:g}_pred.csv"; sub.to_csv(out, index=False)
            msg = f"  box {bs:g}: lưu {out}"
            if gt_split:
                r = official(sub, restrict_gt(load_gt(gt_split), sub, strict=False), per_class=True)
                msg += f"\n     mAP@[.5:.95] {r['map']:.4f} | mAP50 {r['map_50']:.4f} | mAP75 {r['map_75']:.4f} | AR@100 {r['mar_100']:.4f}\n     AP từng nhãn: " + ", ".join(f"{ID2CLASS[c]} {v:.3f}" for c, v in sorted(r["per_class"].items()))
            print(msg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("prepare")
    t = sp.add_parser("train")
    t.add_argument("--weights", default="rtdetr-l.pt"); t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--imgsz", type=int, default=1024); t.add_argument("--batch", type=int, default=16)
    t.add_argument("--workers", type=int, default=8); t.add_argument("--fraction", type=float, default=1.0)
    t.add_argument("--patience", type=int, default=40); t.add_argument("--name", default="rtdetr8")
    p = sp.add_parser("predict")
    p.add_argument("--name", default="rtdetr8"); p.add_argument("--ckpt", default="")
    p.add_argument("--splits", nargs="*", default=["val"]); p.add_argument("--dir", default="", help="thư mục ảnh bất kỳ (ví dụ ảnh test)")
    p.add_argument("--imgsz", type=int, default=1024); p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--max_det", type=int, default=300); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--box_size", type=float, nargs="+", default=[100.0, 101.5])
    a = ap.parse_args()
    {"prepare": lambda: prepare(), "train": lambda: train(a), "predict": lambda: predict(a)}[a.cmd]()
