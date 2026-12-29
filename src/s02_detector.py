"""BLOCK 2 — RT-DETR: phát hiện tâm mọi tế bào (1 lớp "cell") + det_score.

Bước 1 (dựng dataset YOLO):   python src/s02_detector.py prepare
Bước 2 (huấn luyện):          python src/s02_detector.py train --epochs 100 --imgsz 1024 --batch 16 --patience 30 --name rtdetr
Bước 3 (chạy trên ảnh):       python src/s02_detector.py predict --splits train val test
Kết quả: preprocessed_data/pipeline_ver1/detections.csv  (image_filename, x, y, det_score)
         outputs/pipeline_ver1/s02_detector/*.png        (overlay 1 ảnh để quan sát)
Ghi chú: bbox GT cố định 100x100 quanh tâm; ở sát rìa ảnh ta thu nhỏ đối xứng để tâm vẫn đúng.
"""
import argparse
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import WORK, OUT, IMG_DIR, load_annotations, image_path, CROP_SMALL

DATA = WORK / "detector_data"
RUNS = WORK / "detector_runs"
S = 1024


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
            for r in rows.itertuples():
                half = min(CROP_SMALL / 2, r.x, S - r.x, r.y, S - r.y)   # giữ nguyên tâm khi sát rìa
                half = max(half, 8.0)
                lines.append(f"0 {r.x / S:.6f} {r.y / S:.6f} {2 * half / S:.6f} {2 * half / S:.6f}")
            (DATA / "labels" / split / (fname[:-4] + ".txt")).write_text("\n".join(lines) + "\n")
    (DATA / "data.yaml").write_text(f"path: {DATA}\ntrain: images/train\nval: images/val\nnames:\n  0: cell\n")
    print("Đã dựng dataset YOLO tại", DATA)
    print(ann.groupby("split").image_filename.nunique().to_dict(), "ảnh |", len(ann), "box")


def train(a):
    from ultralytics import RTDETR
    model = RTDETR(a.weights)                       # tự tải rtdetr-l.pt nếu chưa có
    model.train(data=str(DATA / "data.yaml"), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                device=0, workers=a.workers, project=str(RUNS), name=a.name, exist_ok=True,
                fraction=a.fraction, seed=0, patience=a.patience, plots=True)


def predict(a):
    from ultralytics import RTDETR
    model = RTDETR(a.ckpt or str(RUNS / a.name / "weights/best.pt"))
    names = []
    for s in a.splits:
        names += sorted(p.name for p in (IMG_DIR / s).glob("*.png"))
    if a.limit:
        names = names[:a.limit]
    rows = []
    for fname in tqdm(names):
        r = model.predict(str(image_path(fname)), imgsz=a.imgsz, conf=a.conf, max_det=a.max_det,
                          device=0, verbose=False)[0]
        b = r.boxes.xywh.cpu().numpy()              # xc, yc, w, h (pixel ảnh gốc 1024)
        sc = r.boxes.conf.cpu().numpy()
        for (x, y, _, _), s_ in zip(b, sc):
            rows.append((fname, float(x), float(y), float(s_)))
    df = pd.DataFrame(rows, columns=["image_filename", "x", "y", "det_score"])
    out_csv = WORK / ("detections.csv" if not a.limit else "detections_limit.csv")   # ghi đè; muốn giữ bản cũ thì đổi tên file trước
    df.to_csv(out_csv, index=False)
    print(f"{len(names)} ảnh, {len(df)} detection ({len(df) / max(1, len(names)):.0f}/ảnh) -> {out_csv}")

    # overlay 1 ảnh (ảnh đầu) để quan sát
    d = OUT / "s02_detector"; d.mkdir(parents=True, exist_ok=True)
    import numpy as _np
    from PIL import Image
    f0 = names[0]
    img = _np.asarray(Image.open(image_path(f0)).convert("RGB"))
    g = df[df.image_filename == f0]
    plt.figure(figsize=(9, 9)); plt.imshow(img)
    plt.scatter(g.x, g.y, c=g.det_score, cmap="autumn", s=25, edgecolors="k", linewidths=.4)
    plt.colorbar(label="det_score"); plt.title(f"{f0}: {len(g)} detection"); plt.axis("off")
    plt.savefig(d / "detections_example.png", dpi=80, bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("prepare")
    t = sp.add_parser("train")
    t.add_argument("--weights", default="rtdetr-l.pt"); t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--imgsz", type=int, default=1024); t.add_argument("--batch", type=int, default=4)
    t.add_argument("--workers", type=int, default=2); t.add_argument("--fraction", type=float, default=1.0)
    t.add_argument("--patience", type=int, default=30, help="dừng sớm sau bao nhiêu epoch không cải thiện (DETR hội tụ chậm nên để lớn)")
    t.add_argument("--name", default="rtdetr", help="tên lần chạy -> detector_runs/<name>/weights/best.pt")
    p = sp.add_parser("predict")
    p.add_argument("--name", default="rtdetr", help="dùng detector_runs/<name>/weights/best.pt")
    p.add_argument("--ckpt", default="", help="hoặc chỉ định thẳng file .pt (ưu tiên hơn --name)")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--imgsz", type=int, default=1024); p.add_argument("--conf", type=float, default=0.05)
    p.add_argument("--max_det", type=int, default=300); p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"prepare": lambda: prepare(), "train": lambda: train(a), "predict": lambda: predict(a)}[a.cmd]()
