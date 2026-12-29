"""BLOCK 19 — Dựng dữ liệu cho fine-tune (s20): cache crop hẹp 100x100 và crop rộng 300x300 (đã qua StainNet, pad trắng) dạng memmap.
Gồm: mọi tế bào CÓ NHÃN (y >= 0) của các fold train, và một mẫu ngẫu nhiên các detection KHÔNG NHÃN (y = -1) làm lớp thứ 9 ("không nhãn", id = 8).
Ảnh hold-out (fold = holdout_fold, mặc định -1 = val chính thức) KHÔNG nằm trong cache; s20 dự đoán trực tiếp trên ảnh hold-out.

Chạy:  python -u src/s19_make_finetune_data.py                      (cần nodes.csv của s03)
       python -u src/s19_make_finetune_data.py --bg_ratio 0           (không có lớp 'không nhãn' -> fine-tune 8 lớp)
Thử nhỏ: --nodes_csv nodes_limit.csv --limit_images 40 --holdout_fold 3 --out_name ft_data_limit
Kết quả: <RIVA_WORK>/<out_name>/{narrow.npy (M,100,100,3), wide.npy (M,300,300,3), meta.csv}   (~300 KB mỗi mẫu)
"""
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import WORK, SEED, CROP_SMALL, CROP_LARGE, NUM_CLASSES, load_image
from s01_preprocess import stainnet_normalize
from s04_crops import crop_pad

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes_csv", default="nodes.csv")
    ap.add_argument("--out_name", default="ft_data")
    ap.add_argument("--bg_ratio", type=float, default=1.0, help="số node không nhãn lấy thêm = bg_ratio x số node có nhãn (0 = không lấy)")
    ap.add_argument("--holdout_fold", type=int, default=-1)
    ap.add_argument("--limit_images", type=int, default=0)
    a = ap.parse_args()

    nodes = pd.read_csv(WORK / a.nodes_csv)
    if a.limit_images:
        nodes = nodes[nodes.image_filename.isin(sorted(nodes.image_filename.unique())[:a.limit_images])]
    nodes = nodes[nodes.fold != a.holdout_fold]
    lab = nodes[nodes.y_label >= 0]
    unl = nodes[(nodes.y_label < 0) & (nodes.source == "det")]
    n_bg = min(len(unl), int(round(a.bg_ratio * len(lab))))
    bg = unl.sample(n_bg, random_state=SEED) if n_bg else unl.iloc[:0]
    sel = pd.concat([lab.assign(label=lab.y_label), bg.assign(label=NUM_CLASSES)], ignore_index=True)
    sel = sel.sort_values(["image_filename", "node_id"]).reset_index(drop=True)
    M = len(sel)
    print(f"{M} mẫu: có nhãn {len(lab)}, không nhãn {len(bg)} | ước tính dung lượng {M * (CROP_SMALL ** 2 + CROP_LARGE ** 2) * 3 / 1e9:.1f} GB")
    print("mẫu mỗi lớp (8 = không nhãn):", sel.label.value_counts().sort_index().to_dict())

    out = WORK / a.out_name; out.mkdir(parents=True, exist_ok=True)
    nar = np.lib.format.open_memmap(out / "narrow.npy", "w+", np.uint8, (M, CROP_SMALL, CROP_SMALL, 3))
    wid = np.lib.format.open_memmap(out / "wide.npy", "w+", np.uint8, (M, CROP_LARGE, CROP_LARGE, 3))
    i = 0
    for f, g in tqdm(sel.groupby("image_filename", sort=True), total=sel.image_filename.nunique()):
        img = stainnet_normalize(load_image(f))
        for r in g.itertuples():
            nar[r.Index] = crop_pad(img, r.x, r.y, CROP_SMALL)[0]
            wid[r.Index] = crop_pad(img, r.x, r.y, CROP_LARGE)[0]
    nar.flush(); wid.flush()
    sel[["node_id", "image_filename", "x", "y", "fold", "label", "source", "det_score"]].to_csv(out / "meta.csv", index=False)
    print("Đã lưu", out)
