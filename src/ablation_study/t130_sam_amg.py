"""T130 · SAM TỰ KHOANH TOÀN ẢNH (automatic mask generation, KHÔNG prompt) làm DETECTOR — trả lời câu hỏi của thầy bằng số liệu.
GPU (SAM ViT-H, lưới điểm --pps × --pps trên ảnh 1024): mỗi mask -> tâm khối + diện tích + điểm IoU dự đoán của SAM.
Ghi <WORK>/raw_sam_amg.csv (mọi mask) và raw_sam_amg_nuc.csv (chỉ mask cỡ nhân: --amin..--amax px², như t102), cột image_filename, x, y, score, area.
Sau đó chấm bằng t129:  python -u .../t129_cellpose_union.py --cand sam_amg_nuc
Chạy:  python -u src/ablation_study/t130_sam_amg.py [--splits val] [--pps 64] [--limit 0]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, images_of, load_image   # noqa: E402


def main(a):
    import torch
    from PIL import Image
    from transformers import pipeline
    dev = 0 if torch.cuda.is_available() else -1
    gen = pipeline("mask-generation", model=a.model, device=dev, torch_dtype=torch.float32)
    names = [n for s in a.splits for n in images_of(s)]
    names = names[: a.limit] if a.limit else names
    rows, t0 = [], time.time()
    for k, f in enumerate(names):
        img = Image.fromarray(load_image(f))
        out = gen(img, points_per_batch=a.ppb, points_per_crop=a.pps, pred_iou_thresh=a.iou, stability_score_thresh=a.stab, crops_n_layers=0)
        for m, s in zip(out["masks"], out["scores"]):
            m = np.asarray(m, bool); ys, xs = np.nonzero(m)
            if len(xs):
                rows.append((f, xs.mean() + 0.5, ys.mean() + 0.5, float(s), int(len(xs))))   # toạ độ hình học (tâm pixel = chỉ số + 0.5)
        if (k + 1) % 10 == 0 or k + 1 == len(names):
            d = pd.DataFrame(rows, columns=["image_filename", "x", "y", "score", "area"])
            print(f"[t130] {k + 1}/{len(names)} ảnh | {len(d) / (k + 1):.0f} mask / ảnh | {(time.time() - t0) / 60:.1f} phút", flush=True)
    d = pd.DataFrame(rows, columns=["image_filename", "x", "y", "score", "area"])
    d.to_csv(WORK / "raw_sam_amg.csv", index=False, float_format="%.4f")
    n = d[(d.area >= a.amin) & (d.area <= a.amax)]; n.to_csv(WORK / "raw_sam_amg_nuc.csv", index=False, float_format="%.4f")
    q = np.percentile(d.area, [10, 50, 90]) if len(d) else [0, 0, 0]
    print(f"-> raw_sam_amg.csv: {len(d) / len(names):.0f} mask / ảnh (diện tích p10/50/90 {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f} px²) | "
          f"raw_sam_amg_nuc.csv (cỡ nhân {a.amin}–{a.amax} px²): {len(n) / len(names):.0f} / ảnh", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--splits", nargs="+", default=["val"]); ap.add_argument("--model", default="facebook/sam-vit-huge")
    ap.add_argument("--pps", type=int, default=64, help="lưới pps × pps điểm (64 -> cách 16 px, đủ dày cho nhân 20–30 px)")
    ap.add_argument("--ppb", type=int, default=128, help="số điểm mỗi lô (giảm nếu thiếu VRAM)")
    ap.add_argument("--iou", type=float, default=0.86); ap.add_argument("--stab", type=float, default=0.92)
    ap.add_argument("--amin", type=int, default=40); ap.add_argument("--amax", type=int, default=8000); ap.add_argument("--limit", type=int, default=0)
    main(ap.parse_args())
