"""TẦNG 2 · bước 1 — Cache token cho các tế bào CÓ NHÃN (y >= 0, kể cả GT bị sót được thêm vào) để train tầng 3,
cộng một mẫu detection KHÔNG NHÃN (y = -1) làm lớp thứ 9 "không nhãn" (id = BG_ID = 8; --bg_ratio x số tế bào có nhãn, 0 = tắt).
Detection không nhãn được lấy mẫu với xác suất tỉ lệ det_score (ưu tiên những tế bào trông giống tế bào có nhãn, chính là thứ cần đẩy xuống khi xếp hạng mAP).
Mỗi hàng = (tế bào, biến thể lật/xoay). Nhãn hiếm (< RARE_THRESH tế bào trong train) ở ảnh train: đủ 8 biến thể; còn lại: biến thể 0.
Mỗi hàng lưu: token nhân (crop 64) / tế bào (crop 128) / ngữ cảnh (crop 256) của UNI2-h (pool GRID x GRID) + mask token hợp lệ,
CLS của crop 128, crop 128 thô (uint8, để tạo ảnh xám + FFT cho ResNet-18), đặc trưng hình thái.
Thống kê chuẩn hoá đặc trưng hình thái (trên train) -> morph_stats.json (t33 dùng lại).

Chạy:  python -u src/t21_tokens.py
Thử nhỏ:  --backbone tiny --device cpu --limit_images 4
Kết quả: <RIVA3_WORK>/tokens/{index.csv, *.npy (memmap), meta.json}
"""
import argparse
import os
import json

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from config import WORK, CLASSES, GRID, RARE_THRESH, CROP_CELL, SEED, BG_ID, load_image, load_mask, slide_of
from features import load_backbone, stainnet_normalize, tokens_for, morph_raw, morph_features, MORPH_STATS, MORPH_DIM

OUT = WORK / os.environ.get("RIVA3_TOK", "tokens")                    # đổi bằng RIVA3_TOK để không ghi đè bản cũ


def plan_rows(lab):
    n_train = lab[lab.split == "train"].y_label.value_counts()
    rows = []
    for r in lab.itertuples():
        rare = r.split == "train" and n_train.get(r.y_label, 0) < RARE_THRESH
        for v in (range(8) if rare else [0]):
            rows.append((r.node_id, v))
    return pd.DataFrame(rows, columns=["node_id", "variant"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", default="nodes.csv"); ap.add_argument("--backbone", default="uni2-h")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--limit_images", type=int, default=0)
    ap.add_argument("--ext", default="", help="ext_nodes.csv của t20 (CRIC, APC): thêm vào tập train của mọi fold")
    ap.add_argument("--bg_ratio", type=float, default=1.0, help="số detection không nhãn = bg_ratio x số tế bào có nhãn (0 = không có lớp 9)")
    a = ap.parse_args()
    nodes = pd.read_csv(WORK / a.nodes)
    lab = nodes[(nodes.y_label >= 0) & nodes.split.isin(["train", "val"])]
    if a.limit_images:
        first = lambda d: sorted(d.groupby(d.image_filename.map(slide_of)).image_filename.min())   # mỗi slide 1 ảnh -> đủ các fold
        keep = first(lab[lab.split == "train"])[:a.limit_images] + first(lab[lab.split == "val"])[:max(1, a.limit_images // 2)]
        lab = lab[lab.image_filename.isin(keep)]
    nuc = pd.read_csv(WORK / "nuclei.csv")
    by_nuc = dict(tuple(nuc[nuc.image_filename.isin(set(lab.image_filename))].groupby("image_filename")))

    # thống kê chuẩn hoá hình thái trên tế bào có nhãn của train
    raws = []
    for f, g in lab[lab.split == "train"].groupby("image_filename"):
        r, h = morph_raw(g[["x", "y"]].to_numpy(), load_mask(f), by_nuc.get(f)); raws.append(r[h])
    R0 = np.concatenate(raws)
    MORPH_STATS.write_text(json.dumps(dict(mean=R0.mean(0).tolist(), std=(R0.std(0) + 1e-6).tolist(), n=len(R0))))

    if a.bg_ratio > 0:                                                    # lớp 9: detection không khớp GT, cùng các ảnh train / val
        pool = nodes[(nodes.y_label < 0) & (nodes.source == "det") & nodes.image_filename.isin(set(lab.image_filename))]
        n_bg = min(len(pool), int(round(a.bg_ratio * len(lab))))
        w = pool.det_score.clip(lower=1e-4).to_numpy(); w = w / w.sum()
        pick = np.random.default_rng(SEED).choice(len(pool), n_bg, replace=False, p=w)
        bg = pool.iloc[pick].copy(); bg["y_label"] = BG_ID
        print(f"lớp 9 'không nhãn': {n_bg} detection (det_score median {bg.det_score.median():.3f}, toàn bộ detection không nhãn: {pool.det_score.median():.3f})")
        lab = pd.concat([lab, bg], ignore_index=True)

    if a.ext:                                                             # dữ liệu ngoài: chỉ biến thể 0, không có mask -> hình thái = 0
        ext = pd.read_csv(WORK / a.ext)
        print(f"dữ liệu ngoài: {len(ext)} tế bào", ext.groupby(ext.y_label.map(dict(enumerate(CLASSES)))).size().to_dict())
        lab = pd.concat([lab, ext], ignore_index=True)
    plan = plan_rows(lab).merge(lab, on="node_id").sort_values(["image_filename", "node_id", "variant"]).reset_index(drop=True)
    plan["row"] = np.arange(len(plan))
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    model = load_backbone(a.backbone, str(dev))
    D, G2, R = model.num_features, GRID * GRID, len(plan)
    OUT.mkdir(parents=True, exist_ok=True)
    mm = lambda n, shape, dt: np.lib.format.open_memmap(OUT / f"{n}.npy", mode="w+", dtype=dt, shape=shape)
    arr = dict(tok_n=mm("tok_n", (R, G2, D), np.float16), tok_c=mm("tok_c", (R, G2, D), np.float16), tok_x=mm("tok_x", (R, G2, D), np.float16),
               val_n=mm("val_n", (R, G2), bool), val_c=mm("val_c", (R, G2), bool), val_x=mm("val_x", (R, G2), bool),
               cls=mm("cls", (R, D), np.float16), crop128=mm("crop128", (R, CROP_CELL, CROP_CELL, 3), np.uint8),
               morph=mm("morph", (R, MORPH_DIM), np.float32))
    print(f"{R} hàng cache ({plan.variant.eq(0).sum()} tế bào + biến thể của nhãn hiếm), D = {D}, {G2} token / crop, "
          f"~{R * 3 * G2 * D * 2 / 1e9:.1f} GB token")
    for f, g in tqdm(plan.groupby("image_filename", sort=False)):
        img = stainnet_normalize(load_image(f), str(dev))
        m = load_mask(f)
        for v, gv in g.groupby("variant"):
            xy = gv[["x", "y"]].to_numpy()
            t = tokens_for(model, img, xy, v, str(dev), a.bs)
            rows = gv.row.to_numpy()
            for k in ("tok_n", "tok_c", "tok_x", "val_n", "val_c", "val_x", "cls", "crop128"):
                arr[k][rows] = t[k]
            r, h = morph_raw(xy, m, by_nuc.get(f))
            arr["morph"][rows] = morph_features(r, h)
    for v in arr.values():
        v.flush()
    plan.rename(columns={"y_label": "label"})[["row", "node_id", "image_filename", "split", "fold", "label", "variant", "source"]] \
        .to_csv(OUT / "index.csv", index=False)
    (OUT / "meta.json").write_text(json.dumps(dict(backbone=a.backbone, D=D, grid=GRID, rows=R)))
    print("theo nhãn (hàng):", plan.groupby(plan.y_label.map(dict(enumerate(CLASSES + ["không nhãn"])))).size().to_dict())
    print("->", OUT)
