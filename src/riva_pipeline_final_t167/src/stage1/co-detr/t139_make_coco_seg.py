"""T139 · Dựng train_coco_seg.json / val_coco_seg.json kiểu đội hạng 1 (config co_dino_5scale_vit_large_coco_instance_isbi_a_final.py cần CẢ box lẫn mask).
RIVA chỉ có box 100 x 100 quanh tâm -> mask = chính hình chữ nhật của box (đã cắt theo mép ảnh). Đội hạng 1 KHÔNG công bố cách họ làm mask:
đây là giả định hợp lý nhất (RIVA không có mask), ghi rõ trong đồ án. Box cắt theo mép ảnh khớp với --edge_fix lúc suy luận của họ
("box chạm mép bị cắt -> dựng lại tâm từ cạnh còn lại").
Chạy:  python src/stage1/co-detr/t139_make_coco_seg.py --out <thư mục annotations của bản train lại>
"""
import argparse
import json
import sys
from pathlib import Path

# THƯ VIỆN
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import ANN_DIR, CLASSES, IMG_DIR   # noqa: E402


# Đổi nhãn một tập sang định dạng COCO, mask là chính hình chữ nhật của khung.
def build(split):
    df = pd.read_csv(ANN_DIR / f"{split}.csv").rename(columns={"class": "cls"})
    files = sorted(p.name for p in (IMG_DIR / split).glob("*.png"))
    images, anns, k = [], [], 0
    for i, n in enumerate(files, 1):
        W, H = Image.open(IMG_DIR / split / n).size
        images.append(dict(id=i, file_name=n, width=W, height=H))
        for r in df[df.image_filename == n].itertuples():
            x1, y1 = max(0.0, r.x - r.width / 2), max(0.0, r.y - r.height / 2)
            x2, y2 = min(float(W), r.x + r.width / 2), min(float(H), r.y + r.height / 2)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            k += 1
            anns.append(dict(id=k, image_id=i, category_id=int(r.cls) + 1, bbox=[x1, y1, x2 - x1, y2 - y1], area=(x2 - x1) * (y2 - y1),
                             iscrowd=0, segmentation=[[x1, y1, x2, y1, x2, y2, x1, y2]]))
    cats = [dict(id=c + 1, name=n) for c, n in enumerate(CLASSES)]
    return dict(images=images, annotations=anns, categories=cats), len(images), len(anns)


# Ghi file cho train và val.
def main(a):
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    for s in ("train", "val"):
        d, ni, na = build(s); (out / f"{s}_coco_seg.json").write_text(json.dumps(d))
        print(f"[t139] {s}: {ni} ảnh, {na} box+mask -> {out / f'{s}_coco_seg.json'}", flush=True)
    print("=== DONE", flush=True)


# Đọc tham số dòng lệnh.
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); main(ap.parse_args())
