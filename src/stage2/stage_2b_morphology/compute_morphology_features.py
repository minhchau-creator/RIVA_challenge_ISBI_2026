"""TẦNG 2b · TÍNH SẴN ĐẶC TRƯNG HÌNH THÁI CHO MỌI NÚT, VÀ GHÉP ĐẦU VÀO CHO KHỐI HIỆU CHỈNH (tầng 2c).

Lệnh:
  stats  thống kê chuẩn hoá 6 số đo CellposeSAM trên tế bào có nhãn của ảnh train      -> <WORK>/morph_stats.json
  nodes  cho mọi nút của <WORK>/t76/<save>/keepers.csv:
           morph.npy  (N, 7)   CellposeSAM 6 số đo đã chuẩn hoá + cờ có mask
           t66.npy    (N, 66)  Tier66
           nc.npy     (N, 11)  NuClick
           nc_tgt.npy (N,)     nhãn Confidence = Dice(mask NuClick click tại nút, mask click tại điểm GT ≤ 33 px), NaN nếu không có GT
Hàm ghép (dùng lúc train / dự đoán):
  branch_inputs(...) -> M (154) nhánh M qua cổng | NC (11) đầu vào Confidence head | R78 = [z_P − TB ảnh 64 | log p − TB ảnh 9 | A 5]

Chạy:  python -u src/stage2/stage_2b_morphology/compute_morphology_features.py stats --nodes nodes.csv
       python -u src/stage2/stage_2b_morphology/compute_morphology_features.py nodes --save ms_bgT1 --bundle ~/riva/monai_bundles
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.spatial import cKDTree

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import WORK, ANN_DIR, FINAL_IMG_DIR, image_path, load_mask, to_geom   # noqa: E402
from stage2.data_preparation.prediction_files import BG, node_dir   # noqa: E402
from stage2.stage_2b_morphology.morphology_formulas import (MORPH_STATS, cellpose_measurements, standardize_cellpose,   # noqa: E402
                                                            log_area_from_standardized, load_nuclick, nuclick_features, tier66_features)
from stage2.stage_2b_morphology.in_image_comparison import (cell_weights, rel_in_image, robust_standardize,   # noqa: E402
                                                            nucleus_context, image_relative)


# =============================================================================================
# 1. Ghép đầu vào cho khối hiệu chỉnh
# =============================================================================================
def branch_inputs(nodes, B, Zp, tier66, nuclick, A, stats=None):
    """nodes: bảng nút; B (N, 9) log p v5; Zp (N, 64) z sau PCA; tier66 (N, 66); nuclick (N, 11); A (N, 5) (nucleus_context).
    stats = None -> học thống kê chuẩn hoá (lúc train) ; dict -> dùng lại (lúc dự đoán).
    Trả M (N, 154), NC (N, 11), R78 (N, 78), stats {"m", "d", "r"}."""
    fit = stats is None; S = {} if fit else stats
    X77 = np.concatenate([tier66, nuclick], 1).astype(np.float32)                    # 66 Tier66 + 11 NuClick, giá trị tuyệt đối
    X77_std, S["m"] = robust_standardize(X77, None if fit else S["m"])
    NC = X77_std[:, 66:77]                                                            # 11 số NuClick đã chuẩn hoá -> Confidence head
    d, q = rel_in_image(nodes, X77, cell_weights(B))                                  # so trong ảnh: x − trung vị, hạng %
    d_std, S["d"] = robust_standardize(d, None if fit else S["d"])
    M = np.concatenate([d_std, np.nan_to_num(q - 0.5, nan=0.0)], 1).astype(np.float32)
    R78, S["r"] = robust_standardize(np.concatenate([image_relative(nodes, B, Zp), A], 1), None if fit else S["r"])
    return M, NC, R78, S


def branch_inputs_from_files(D, nodes, rows, B, Zp, stats=None):
    """Như branch_inputs, đọc t66.npy / nc.npy / morph.npy tính sẵn (dòng `rows` của keepers.csv) và bảng nhân nuclei.csv."""
    tier66 = np.load(D / "t66.npy", mmap_mode="r")[rows]
    nuclick = np.load(D / "nc.npy", mmap_mode="r")[rows]
    morph = np.load(D / "morph.npy", mmap_mode="r")[rows].astype(np.float32)
    A = nucleus_context(nodes, log_area_from_standardized(morph))
    return branch_inputs(nodes, B, Zp, tier66, nuclick, A, stats)


# =============================================================================================
# 2. Lệnh 'stats': thống kê chuẩn hoá 6 số đo CellposeSAM
# =============================================================================================
def compute_stats(nodes_file):
    nodes = pd.read_csv(WORK / nodes_file)
    labeled = nodes[(nodes.y_label >= 0) & (nodes.split == "train")]                 # tế bào có nhãn của ảnh train
    nuclei_of = dict(tuple(pd.read_csv(WORK / "nuclei.csv").groupby("image_filename")))
    values = []
    for name, g in labeled.groupby("image_filename"):
        m, has = cellpose_measurements(g[["x", "y"]].to_numpy(), load_mask(name), nuclei_of.get(name))
        values.append(m[has])
    values = np.concatenate(values)
    MORPH_STATS.write_text(json.dumps({"mean": values.mean(0).tolist(), "std": (values.std(0) + 1e-6).tolist(), "n": len(values)}))
    print(f"-> {MORPH_STATS} ({len(values)} tế bào train có mask)", flush=True)


# =============================================================================================
# 3. Lệnh 'nodes': morph.npy, t66.npy, nc.npy, nc_tgt.npy cho mọi nút
# =============================================================================================
def image_file(name, split):
    return FINAL_IMG_DIR / name if split == "final" else image_path(name)


def read_rgb(name, split):
    with Image.open(image_file(name, split)) as im:
        return np.asarray(im.convert("RGB"))


def nearest_gt(nodes, radius):
    """Điểm GT gần nhất ≤ radius px cho từng nút (toạ độ hình học); NaN nếu không có hoặc split không có nhãn."""
    ref = np.full((len(nodes), 2), np.nan)
    for split in ("train", "val"):
        ann = pd.read_csv(ANN_DIR / f"{split}.csv")
        gt_of = {n: to_geom(g[["x", "y"]].to_numpy(float)) for n, g in ann.groupby("image_filename")}
        for name, rows in nodes.groupby("image_filename").indices.items():
            if nodes.split.iat[rows[0]] != split or name not in gt_of:
                continue
            d, j = cKDTree(gt_of[name]).query(nodes[["x", "y"]].to_numpy(float)[rows]); ok = d <= radius
            ref[rows[ok]] = gt_of[name][j[ok]]
    return ref


def compute_node_features(a):
    D = node_dir(a.save); K = pd.read_csv(D / "keepers.csv"); XY = K[["x", "y"]].to_numpy(float)
    groups = list(K.groupby(["image_filename", "split"]).indices.items()); t0 = time.time()

    if not (D / "morph.npy").exists():                                               # A. CellposeSAM
        nuclei = pd.read_csv(WORK / "nuclei.csv"); nuclei = nuclei[nuclei.image_filename.isin(set(K.image_filename))]
        nuclei_of = dict(tuple(nuclei.groupby("image_filename")))
        morph = np.zeros((len(K), 7), np.float32)
        for name, rows in K.groupby("image_filename", sort=False).indices.items():
            morph[rows] = standardize_cellpose(*cellpose_measurements(XY[rows], load_mask(name), nuclei_of.get(name)))
        np.save(D / "morph.npy", morph); print(f"-> morph.npy {morph.shape}", flush=True)

    if not (D / "t66.npy").exists():                                                 # C. Tier66 (CPU, nhiều luồng)
        T = np.zeros((len(K), 66), np.float32)

        def one(item):
            (name, split), rows = item
            return rows, tier66_features(read_rgb(name, split), XY[rows])
        with ThreadPoolExecutor(a.workers) as ex:
            for k, (rows, v) in enumerate(ex.map(one, groups)):
                T[rows] = v
                if k % 100 == 0:
                    print(f"   Tier66 {k + 1}/{len(groups)} ảnh ({(time.time() - t0) / 60:.1f} phút)", flush=True)
        np.save(D / "t66.npy", T); print(f"-> t66.npy {T.shape}", flush=True)

    if not (D / "nc.npy").exists():                                                  # B. NuClick + nhãn Confidence
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); net = load_nuclick(a.bundle, dev)
        ref = nearest_gt(K, a.ref_px); NC = np.full((len(K), 12), np.nan, np.float32); t0 = time.time()
        for k, ((name, split), rows) in enumerate(groups):
            try:
                cp = load_mask(name); cp = None if cp is None else np.asarray(cp)
            except Exception:
                cp = None
            NC[rows] = nuclick_features(net, dev, read_rgb(name, split), XY[rows], XY[rows], a.scale, 6.0, cp, ref=ref[rows])
            if k % 100 == 0:
                print(f"   NuClick {k + 1}/{len(groups)} ảnh ({(time.time() - t0) / 60:.1f} phút)", flush=True)
        np.save(D / "nc.npy", NC[:, :11]); np.save(D / "nc_tgt.npy", NC[:, 11]); print(f"-> nc.npy {NC[:, :11].shape}, nc_tgt.npy", flush=True)

    target = np.load(D / "nc_tgt.npy")
    for split in ("train", "val"):
        m = (K.split == split).to_numpy(); y = K.Y.to_numpy()[m]; t = np.nan_to_num(target[m], nan=0.0)
        print(f"{split}: nhãn Confidence TB: nút có nhãn {t[y != BG].mean():.3f} | nút nền {t[y == BG].mean():.3f} "
              f"| nút có GT ≤ {a.ref_px:g} px {np.isfinite(target[m]).mean():.1%}", flush=True)
    print("=== DONE morphology features", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats"); s.add_argument("--nodes", default="nodes.csv")
    n = sub.add_parser("nodes"); n.add_argument("--save", default="ms_bgT1"); n.add_argument("--bundle", required=True, help="thư mục gói MONAI NuClick")
    n.add_argument("--scale", type=float, default=0.5); n.add_argument("--ref_px", type=float, default=33.0); n.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    compute_stats(a.nodes) if a.cmd == "stats" else compute_node_features(a)
