"""TẦNG 5 · model phụ 8 lớp (YOLO Ultralytics bất kỳ, ví dụ YOLO26 train trên RIVA + CRIC + APC) để trộn xác suất lớp ở t51.
- Lớp được ánh xạ theo TÊN (model.names -> CLASSES của RIVA), không phụ thuộc thứ tự lớp của model.
- NMS theo từng lớp (mặc định của Ultralytics): cùng một tế bào có thể có nhiều box với các lớp khác nhau -> t51 lấy điểm cao nhất mỗi lớp.
- Ghi <RIVA3_WORK>/raw_<name>.csv : image_filename, x, y, score, class (toạ độ HÌNH HỌC, như các raw_*.csv khác).
- --eval: chấm riêng model phụ trên val bằng bộ chấm chính thức (mỗi box 1 dòng, box 100 x 100) để so với pipeline.

Chạy:  python src/ablation_study/t52_aux_yolo.py --ckpt <best.pt> --name yolo_aux --splits val test final --eval
Sau đó: python src/t51_submit.py --preds C_s0 C_s1 C_s2 --codino yolo_aux --topk 3 --alpha 1 1.25 --box 100 --w 0 0.25 0.5 0.75
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import WORK, CLASSES, ANN_DIR, image_path, images_of, to_geom, to_label

warnings.filterwarnings("ignore")


def class_map(names):
    """{id của model: id RIVA} theo tên lớp (không phân biệt hoa thường)."""
    riva = {c.upper(): i for i, c in enumerate(CLASSES)}
    m = {int(k): riva.get(str(v).upper()) for k, v in names.items()}
    miss = [names[k] for k, v in m.items() if v is None]
    assert not miss, f"tên lớp không có trong RIVA: {miss}"
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--name", default="yolo_aux")
    ap.add_argument("--splits", nargs="+", default=["val", "test", "final"])
    ap.add_argument("--imgsz", type=int, default=640, help="dùng đúng imgsz lúc train của model phụ")
    ap.add_argument("--conf", type=float, default=0.001); ap.add_argument("--max_det", type=int, default=1000)
    ap.add_argument("--device", default="0"); ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.ckpt)
    cmap = class_map(model.names)
    print("ánh xạ lớp (model -> RIVA):", {model.names[k]: CLASSES[v] for k, v in cmap.items()})
    rows = []
    for f in tqdm([n for s in a.splits for n in images_of(s)]):
        r = model.predict(str(image_path(f)), imgsz=a.imgsz, conf=a.conf, max_det=a.max_det, device=a.device, verbose=False)[0]
        xyxy = r.boxes.xyxy.cpu().double().numpy()
        c = np.array([cmap[int(k)] for k in r.boxes.cls.cpu().numpy()], dtype=int)
        xy = to_geom(np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2], 1)) if len(xyxy) else np.zeros((0, 2))
        rows.append(pd.DataFrame(dict(image_filename=f, x=xy[:, 0], y=xy[:, 1], score=r.boxes.conf.cpu().double().numpy(), **{"class": c})))
    df = pd.concat(rows, ignore_index=True)
    out = WORK / f"raw_{a.name}.csv"
    df.to_csv(out, index=False, float_format="%.6f")
    print(f"{df.image_filename.nunique()} ảnh, {len(df)} box ({len(df) / max(1, df.image_filename.nunique()):.0f}/ảnh) -> {out}")
    if a.eval and "val" in a.splits:
        from t51_submit import official_map
        v = df[df.image_filename.isin(set(images_of("val")))]
        lab = to_label(v[["x", "y"]].to_numpy())
        pred = pd.DataFrame(dict(image_filename=v.image_filename, x=lab[:, 0], y=lab[:, 1], width=100.0, height=100.0, conf=v.score, **{"class": v["class"]}))
        pred = pred.sort_values("conf", ascending=False).groupby(["image_filename", "class"]).head(100)
        gts = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]
        gts = gts[gts.image_filename.isin(set(pred.image_filename))]
        print("model phụ, riêng trên val (bộ chấm chính thức):", official_map(pred, gts))
