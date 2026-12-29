"""TẦNG 2 · bước 0 — Dữ liệu NGOÀI (CRIC, APC) cho tầng 3: tâm tế bào + nhãn Bethesda, đưa về CÙNG TỈ LỆ PIXEL với RIVA.
- CRIC (COCO, box 60 x 60 quanh nhân) và APC (YOLO, box bao cả tế bào): tâm = tâm box.
- Lớp ánh xạ theo TÊN (ASC-US -> ASCUS, ASC-H -> ASCH, ...). Không có ENDO / INFL: hai lớp này vẫn chỉ học từ RIVA.
- Tỉ lệ: ảnh được co giãn theo hệ số --scale_cric / --scale_apc (đo bằng đường kính nhân NILM: RIVA 26.1 px, CRIC 30.0 px, APC 55.8 px
  -> 0.87 và 0.47), rồi lưu JPEG vào <RIVA3_WORK>/ext_images/. Toạ độ tâm nhân cùng hệ số.
- CRIC xuất từ Roboflow có bản sao augment của cùng ảnh gốc (816 ảnh / 395 ảnh gốc): chỉ giữ 1 bản mỗi ảnh gốc.
- Giới hạn --cap tế bào mỗi (nguồn, lớp) để tiết kiệm đĩa (NILM của CRIC có ~14 000).
- Ghi <RIVA3_WORK>/ext_nodes.csv (cùng cột với nodes.csv): split = 'ext', fold = 99 (luôn ở tập TRAIN của mọi fold, không bao giờ vào val),
  source = 'ext_cric' | 'ext_apc'. Dùng bằng: t21_tokens.py --ext ext_nodes.csv

Chạy:  python src/ablation_study/t20_external.py --cric data/CRIC --apc data/APCData_YOLO --cap 2000
"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from config import WORK, CLASSES, SEED, ROOT

EXT_DIR = WORK / "ext_images"
ALIAS = {"ASC-US": "ASCUS", "ASC-H": "ASCH", "L-SIL": "LSIL", "H-SIL": "HSIL", "CARCINOMA": "SCC"}


def riva_id(name):
    n = str(name).strip().upper()
    n = ALIAS.get(n, n)
    return CLASSES.index(n) if n in CLASSES else None


def read_cric(root):
    rows, seen = [], set()
    for split in ("train", "valid", "test"):
        f = Path(root) / split / "_annotations.coco.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        cat = {c["id"]: riva_id(c["name"]) for c in d["categories"]}
        keep = {}
        for im in sorted(d["images"], key=lambda i: i["file_name"]):
            orig = im.get("extra", {}).get("name", im["file_name"])
            if orig in seen:                                             # bản sao augment của Roboflow
                continue
            seen.add(orig); keep[im["id"]] = (Path(root) / split / im["file_name"], orig)
        for a in d["annotations"]:
            if a["image_id"] in keep and cat.get(a["category_id"]) is not None:
                x, y, w, h = a["bbox"]
                path, orig = keep[a["image_id"]]
                rows.append(("cric", str(path), Path(orig).stem, x + w / 2, y + h / 2, cat[a["category_id"]]))
    return rows


def read_apc(root):
    names = [l.strip() for l in open(Path(root) / "classes.txt") if l.strip()]
    cmap = {i: riva_id(n) for i, n in enumerate(names)}
    rows = []
    for p in sorted(glob.glob(str(Path(root) / "images" / "*"))):
        lb = Path(root) / "labels" / (Path(p).stem + ".txt")
        if not lb.exists():
            continue
        W, H = Image.open(p).size
        for line in open(lb):
            t = line.split()
            if len(t) >= 5 and cmap.get(int(t[0])) is not None:
                rows.append(("apc", p, Path(p).stem.split("_jpg.rf.")[0], float(t[1]) * W, float(t[2]) * H, cmap[int(t[0])]))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cric", default=str(ROOT / "data/CRIC")); ap.add_argument("--apc", default=str(ROOT / "data/APCData_YOLO"))
    ap.add_argument("--scale_cric", type=float, default=0.87); ap.add_argument("--scale_apc", type=float, default=0.47)
    ap.add_argument("--cap", type=int, default=2000, help="tối đa số tế bào mỗi (nguồn, lớp)")
    a = ap.parse_args()
    rows = (read_cric(a.cric) if os.path.isdir(a.cric) else []) + (read_apc(a.apc) if os.path.isdir(a.apc) else [])
    df = pd.DataFrame(rows, columns=["src", "path", "stem", "x", "y", "y_label"])
    print("trước giới hạn:", df.groupby(["src", df.y_label.map(dict(enumerate(CLASSES)))]).size().unstack(fill_value=0).to_string())
    df = df.sample(frac=1.0, random_state=SEED).groupby(["src", "y_label"]).head(a.cap)      # lấy ngẫu nhiên tối đa cap / (nguồn, lớp)
    scale = {"cric": a.scale_cric, "apc": a.scale_apc}
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for (src, path), g in tqdm(df.groupby(["src", "path"])):
        s = scale[src]
        name = f"ext_{src}_{g.stem.iloc[0]}.jpg"
        dst = EXT_DIR / name
        if not dst.exists():
            im = Image.open(path).convert("RGB")
            im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC).save(dst, quality=95)
        out.append(pd.DataFrame(dict(image_filename=name, x=g.x.to_numpy() * s, y=g.y.to_numpy() * s, y_label=g.y_label.to_numpy(),
                                     source=f"ext_{src}")))
    ext = pd.concat(out, ignore_index=True)
    ext.insert(0, "node_id", 10_000_000 + np.arange(len(ext)))              # không trùng node_id của RIVA
    ext["split"] = "ext"; ext["fold"] = 99; ext["det_score"] = 1.0; ext["match_dist"] = np.nan
    ext = ext[["node_id", "image_filename", "split", "fold", "x", "y", "det_score", "y_label", "source", "match_dist"]]
    ext.to_csv(WORK / "ext_nodes.csv", index=False, float_format="%.4f")
    print("\nsau giới hạn:", ext.groupby(["source", ext.y_label.map(dict(enumerate(CLASSES)))]).size().unstack(fill_value=0).to_string())
    print(f"-> {WORK / 'ext_nodes.csv'} ({len(ext)} tế bào, {ext.image_filename.nunique()} ảnh) | ảnh: {EXT_DIR}")
