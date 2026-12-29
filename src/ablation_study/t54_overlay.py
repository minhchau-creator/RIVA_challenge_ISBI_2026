"""Overlay dự đoán (file nộp bài) lên ảnh để phân tích lỗi; nhiều file -> các panel cạnh nhau, cùng ảnh.
- Mỗi panel: N tế bào conf cao nhất (mỗi vị trí chỉ vẽ nhãn conf cao nhất, vì top-k tạo nhiều dòng cùng chỗ), box S x S màu theo lớp + nhãn + conf.
- --gt (tuỳ chọn, ví dụ val.csv): GT vẽ ô vuông mảnh + chấm tâm, cùng màu lớp, trên MỌI panel.
- summary.csv: mỗi (ảnh, panel) tỉ lệ lớp của N tế bào đầu + chẩn đoán của slide đọc từ tên ảnh (ví dụ 'HSIL_12_patch03' -> HSIL).

Chạy:  python src/ablation_study/t54_overlay.py --pred "v3 RIVA=outputs/pipeline_3/results_final.csv" \
           "v3 + YOLO cũ=outputs/pipeline_3/final_fuse_old.csv" --top 30 --out outputs/pipeline_3/overlay_final
       (val, có GT)  ... --gt data/riva_preliminar/annotations/val.csv --out outputs/pipeline_3/overlay_val
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from config import CLASSES, image_path

COLORS = {"NILM": (46, 160, 67), "ENDO": (23, 190, 207), "INFL": (255, 127, 14), "ASCUS": (188, 189, 34),
          "LSIL": (31, 119, 180), "HSIL": (214, 39, 40), "ASCH": (148, 103, 189), "SCC": (227, 119, 194)}


def font(size):
    for f in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def top_cells(d, n):
    """Mỗi vị trí giữ dòng conf cao nhất, rồi lấy n vị trí conf cao nhất."""
    d = d.sort_values("conf", ascending=False)
    key = d.x.round(1).astype(str) + "_" + d.y.round(1).astype(str)
    return d[~key.duplicated()].head(n)


def slide_dx(name):
    head = name.split("_")[0].upper()
    return head if head in CLASSES else head


def draw_panel(img, cells, gt, title, box, F, Fs):
    im = img.copy(); dr = ImageDraw.Draw(im, "RGBA"); h = box / 2
    if gt is not None:
        for x, y, k in zip(gt.x, gt.y, gt["class"]):
            c = COLORS[CLASSES[int(k)]]
            dr.rectangle([x - h, y - h, x + h, y + h], outline=c + (230,), width=2)
            dr.ellipse([x - 5, y - 5, x + 5, y + 5], fill=c + (255,), outline=(255, 255, 255, 255))
    for rank, (x, y, k, cf) in enumerate(zip(cells.x, cells.y, cells["class"], cells.conf)):
        name = CLASSES[int(k)]; c = COLORS[name]
        dr.rectangle([x - h, y - h, x + h, y + h], outline=c + (255,), width=4 if rank < 10 else 2)
        t = f"{rank + 1}.{name} {cf:.2f}"
        tw = dr.textlength(t, font=Fs)
        dr.rectangle([x - h, y - h - 17, x - h + tw + 6, y - h], fill=c + (215,))
        dr.text((x - h + 3, y - h - 16), t, fill=(255, 255, 255), font=Fs)
    dr.rectangle([0, 0, im.width, 34], fill=(0, 0, 0, 170))
    dr.text((8, 5), title, fill=(255, 255, 255), font=F)
    return im


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="+", required=True, help='"tên panel=đường dẫn csv" (cột image_filename, x, y, conf, class)')
    ap.add_argument("--gt", default="", help="csv nhãn (val.csv) nếu có")
    ap.add_argument("--top", type=int, default=30); ap.add_argument("--box", type=float, default=100)
    ap.add_argument("--images", nargs="*", default=[], help="chỉ vẽ các ảnh này (mặc định: mọi ảnh có trong file đầu)")
    ap.add_argument("--out", default="outputs/pipeline_3/overlay"); ap.add_argument("--scale", type=float, default=0.75)
    a = ap.parse_args()
    panels = []
    for s in a.pred:
        name, path = s.split("=", 1)
        panels.append((name, pd.read_csv(path)))
    gt = pd.read_csv(a.gt)[["image_filename", "x", "y", "width", "height", "class"]] if a.gt else None
    names = a.images or sorted(panels[0][1].image_filename.unique())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    F, Fs = font(22), font(13)
    rows = []
    for f in tqdm(names):
        img = Image.open(image_path(f)).convert("RGB")
        g = gt[gt.image_filename == f] if gt is not None else None
        ims = []
        for pname, d in panels:
            cells = top_cells(d[d.image_filename == f], a.top)
            ims.append(draw_panel(img, cells, g, f"{pname} | {f} | top {a.top}", a.box, F, Fs))
            share = cells["class"].map(dict(enumerate(CLASSES))).value_counts(normalize=True)
            rows.append(dict(image=f, slide_dx=slide_dx(f), panel=pname, n=len(cells),
                             **{c: round(float(share.get(c, 0)) * 100, 1) for c in CLASSES}))
        W = sum(i.width for i in ims); canvas = Image.new("RGB", (W, img.height), "white"); x = 0
        for i in ims:
            canvas.paste(i, (x, 0)); x += i.width
        if a.scale != 1:
            canvas = canvas.resize((int(canvas.width * a.scale), int(canvas.height * a.scale)), Image.LANCZOS)
        canvas.save(out / (Path(f).stem + ".jpg"), quality=90)
    s = pd.DataFrame(rows); s.to_csv(out / "summary.csv", index=False)
    by = s.groupby(["slide_dx", "panel"])[CLASSES].mean().round(1)
    print("Tỉ lệ (%) lớp của top-N tế bào, trung bình theo chẩn đoán slide (từ tên ảnh):\n" + by.to_string())
    print(f"-> {out} ({len(names)} ảnh)")
