"""TẦNG 1 · bước 0 — Bảng nhân tế bào từ mask CellposeSAM (RIVA_mask, đã chạy sẵn cho train / val / test_prelim / test_final).
Mỗi nhân: id, tâm khối (toạ độ HÌNH HỌC: tâm pixel = chỉ số + 0.5), diện tích, chu vi, độ tròn 4πA/P², độ đặc, độ lệch tâm.
Dùng cho: hiệu chỉnh tâm (điểm xuất phát, kênh mask) và đặc trưng hình thái ở tầng 2.
Khoảng diện tích 'bình thường' = phân vị 1–99 % diện tích các nhân chứa một điểm GT (train) -> nuclei_area_range.json.

Chạy:  python src/stage0/nuclei_table.py
Kết quả: <RIVA3_WORK>/nuclei.csv, nuclei_area_range.json
"""
# THƯ VIỆN
import json

import numpy as np
import pandas as pd
from skimage.measure import regionprops_table
from tqdm import tqdm

from config import WORK, MASK_DIR, load_annotations

# CHƯƠNG TRÌNH CHÍNH
if __name__ == "__main__":
    rows = []
    paths = sorted(MASK_DIR.glob("*/*.npz"))
    # KHỐI 1. Với mỗi mask: đo tâm, diện tích, chu vi, độ tròn của từng nhân.
    for p in tqdm(paths):
        m = np.load(p)["mask"]
        if m.max() == 0:
            continue
        t = pd.DataFrame(regionprops_table(m, properties=("label", "area", "centroid", "perimeter", "solidity", "eccentricity")))
        t = t.rename(columns={"label": "nuc_id", "centroid-0": "cy", "centroid-1": "cx"})
        t["cx"] += 0.5; t["cy"] += 0.5                                       # chỉ số pixel -> toạ độ hình học liên tục
        t["circularity"] = (4 * np.pi * t.area / np.maximum(t.perimeter, 1e-6) ** 2).clip(0, 1)
        t.insert(0, "image_filename", p.stem + ".png")
        t.insert(1, "mask_split", p.parent.name)
        rows.append(t)
    nuc = pd.concat(rows, ignore_index=True)
    nuc.to_csv(WORK / "nuclei.csv", index=False)

    # KHỐI 2. Tìm khoảng diện tích bình thường của nhân (bỏ 1% nhỏ nhất và 1% lớn nhất),
    # dùng để loại mask sai.
    # diện tích nhân 'bình thường': nhân chứa điểm GT trong tập train
    ann = load_annotations()
    tr = ann[ann.split == "train"]
    areas = []
    by_img = dict(tuple(nuc.groupby("image_filename")))
    for f, g in tr.groupby("image_filename"):
        p = MASK_DIR / "train" / (f[:-4] + ".npz")
        if not p.exists() or f not in by_img:
            continue
        m = np.load(p)["mask"]
        ids = m[np.clip(g.y.to_numpy().astype(int), 0, 1023), np.clip(g.x.to_numpy().astype(int), 0, 1023)]
        a = by_img[f].set_index("nuc_id").area
        areas += [a[i] for i in ids if i > 0 and i in a.index]
    lo, hi = np.percentile(areas, [1, 99])
    (WORK / "nuclei_area_range.json").write_text(json.dumps({"area_min": float(lo), "area_max": float(hi), "n": len(areas)}))
    print(f"{len(paths)} ảnh, {len(nuc)} nhân -> {WORK / 'nuclei.csv'}")
    print(f"Diện tích nhân chứa GT (train): p1 = {lo:.0f}, p99 = {hi:.0f} px² (n = {len(areas)}) -> nuclei_area_range.json")
