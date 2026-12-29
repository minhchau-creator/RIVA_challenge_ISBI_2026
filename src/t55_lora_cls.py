"""TẦNG 5 · detector + UNI2-h LoRA (crop 224 gốc). --lora_ckpt chứa "{f}" -> trung bình 5 checkpoint fold (t57); --tta: + 8 lật / xoay.
Dựng lại pipeline CŨ (file nộp 0.15): detector -> crop 224 quanh tâm -> UNI2-h + LoRA (repo ai4cytology) phân loại lại.
Dùng NGUYÊN các hàm của repo ai4cytology (load_fm, crop_square, build_transform) để khớp với pipeline cũ:
  crop 224 x 224 trên ảnh GỐC (không StainNet), pad soi gương ở mép; Resize 244 -> CenterCrop 224; LoRA rank 2 (q, v).
- Đầu vào: raw_<det>.csv của t52 (toạ độ HÌNH HỌC, có score, có thể nhiều box / tế bào với lớp khác nhau).
  Gộp không phân lớp: trong bán kính --merge_px giữ box score cao nhất (det_score = score đó).
- Lớp của LoRA theo thứ tự CRIC (NILM, INFL, ENDO, ASCUS, LSIL, ASCH, HSIL, SCC) -> ánh xạ theo TÊN sang RIVA.
- Ghi <RIVA3_WORK>/raw_<name>.csv : top-k lớp mỗi tế bào, score = det^alpha · p_LoRA(lớp), toạ độ hình học
  -> dùng làm --aux cho t53 (chọn w trên val), hoặc chấm riêng bằng --eval.

Chạy (server):  python t52_aux_yolo.py (nhánh ver2) --ckpt ~/ai4cytology/models/checkpoints/detect_classification_yolov26/yolov26.pt \
                     --name yolo_cric --splits val test final
                python src/t55_lora_cls.py --det yolo_cric --name lora_old --eval \
                     --research ~/ai4cytology --lora_ckpt ~/ai4cytology/outputs/lora_full/uni2h/lr3e-4/lora_head.pth
"""
import argparse
import importlib.util
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.spatial import cKDTree
from tqdm import tqdm

from config import WORK, OUT, N_FOLDS, CLASSES, ANN_DIR, MAX_DET_PER_CLASS, image_path, images_of, to_label

warnings.filterwarnings("ignore")
LORA_CLASSES = ["NILM", "INFL", "ENDO", "ASCUS", "LSIL", "ASCH", "HSIL", "SCC"]       # thứ tự lớp của checkpoint LoRA (repo ai4cytology)


def import_research(root):
    """Nạp load_fm / crop_square / build_transform từ repo ai4cytology (giống eval_fm_on_boxes.py)."""
    root = Path(root).expanduser()
    for p in (root / "src", root / "src" / "models", root / "scripts" / "preprocessing", root / "scripts" / "evaluation"):
        sys.path.insert(0, str(p))
    from crop_common import crop_square
    spec = importlib.util.spec_from_file_location("eval_fm_on_boxes", root / "scripts" / "evaluation" / "eval_fm_on_boxes.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.load_fm, crop_square


def merge_points(g, px):
    """Gộp các box gần nhau (không phân lớp): giữ box score cao nhất trong bán kính px."""
    g = g.sort_values("score", ascending=False)
    xy = g[["x", "y"]].to_numpy(); tree = cKDTree(xy); alive = np.ones(len(g), bool); keep = []
    for i in range(len(g)):
        if alive[i]:
            keep.append(i); alive[tree.query_ball_point(xy[i], px)] = False
    return g.iloc[keep]


@torch.no_grad()
def lora_probs(model, tf, crops, dev, bs=64):
    out = []
    for i in range(0, len(crops), bs):
        x = torch.stack([tf(Image.fromarray(c)) for c in crops[i:i + bs]]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out.append(torch.softmax(model(x).float(), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(LORA_CLASSES)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True, help="tên trong raw_<det>.csv (t52)"); ap.add_argument("--name", default="lora_old")
    ap.add_argument("--research", default="~/ai4cytology", help="gốc repo ai4cytology (có src/, scripts/)")
    ap.add_argument("--encoder", default="uni2h"); ap.add_argument("--lora_ckpt", required=True); ap.add_argument("--rank", type=int, default=2)
    ap.add_argument("--side", type=int, default=224); ap.add_argument("--merge_px", type=float, default=8.0)
    ap.add_argument("--min_score", type=float, default=0.01); ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=1.0); ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--tta", action="store_true", help="trung bình 8 phép lật / xoay của crop")
    ap.add_argument("--stain", action="store_true", help="crop trên ảnh đã StainNet (khớp LoRA train bằng t57 --stain)")
    ap.add_argument("--splits", nargs="*", default=[], help="chỉ chạy ảnh của các split này (ví dụ val test final)")
    ap.add_argument("--dedup", type=float, default=0.0, help="gộp trùng cùng lớp (px) như t51, áp cho cả --eval lẫn --submit")
    ap.add_argument("--submit", action="store_true", help="ghi OUT/t55_submit/<name>_{final,test_prelim}.csv (định dạng trang nộp)")
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    load_fm, crop_square = import_research(a.research)
    ckpts = [a.lora_ckpt.replace("{f}", str(f)) for f in range(N_FOLDS)] if "{f}" in a.lora_ckpt else [a.lora_ckpt]
    to_riva = np.array([CLASSES.index(c) for c in LORA_CLASSES])
    det = pd.read_csv(WORK / f"raw_{a.det}.csv")
    det = det[det.score >= a.min_score]
    if a.splits:
        det = det[det.image_filename.isin(set().union(*[images_of(s) for s in a.splits]))]
    groups = {f: merge_points(g, a.merge_px) for f, g in det.groupby("image_filename")}
    acc = {f: 0.0 for f in groups}                                         # tổng xác suất qua các checkpoint (và biến thể TTA)
    for ck in ckpts:
        cwd = os.getcwd(); os.chdir(Path(a.research).expanduser())           # fm_encoders.py dùng đường dẫn tương đối models/checkpoints/...
        try:
            model, tf = load_fm(a.encoder, str(Path(ck).expanduser()), dev, rank=a.rank)
        finally:
            os.chdir(cwd)
        for f, g in tqdm(groups.items(), desc=Path(ck).parent.name):
            img = np.asarray(Image.open(image_path(f)).convert("RGB"))
            if a.stain:
                from features import stainnet_normalize
                img = stainnet_normalize(img, str(dev))
            lab = to_label(g[["x", "y"]].to_numpy())                        # crop trên toạ độ ảnh (như pipeline cũ)
            crops = [crop_square(img, cy, cx, a.side) for cx, cy in lab]
            for k in (range(8) if a.tta else [0]):                          # 8 phép lật / xoay của crop vuông
                ck_crops = [np.ascontiguousarray(np.rot90(c[:, ::-1] if k >= 4 else c, k % 4)) for c in crops]
                acc[f] = acc[f] + lora_probs(model, tf, ck_crops, dev)
        del model; torch.cuda.empty_cache()
    rows = []
    for f, g in groups.items():
        P = np.zeros((len(g), len(CLASSES))); P[:, to_riva] = acc[f] / (len(ckpts) * (8 if a.tta else 1))
        top = np.argsort(-P, 1)[:, :a.topk]; s = g.score.to_numpy()
        for i, (x, y) in enumerate(g[["x", "y"]].to_numpy()):
            for c in top[i]:
                rows.append((f, x, y, float(s[i] ** a.alpha * P[i, c]), int(c)))
    out = pd.DataFrame(rows, columns=["image_filename", "x", "y", "score", "class"])
    out.to_csv(WORK / f"raw_{a.name}.csv", index=False, float_format="%.6f")
    print(f"{out.image_filename.nunique()} ảnh, {len(out)} dòng -> {WORK / f'raw_{a.name}.csv'}")
    from t51_submit import official_map, dedup_class

    def to_sub(v):                                                         # raw (toạ độ ảnh) -> dòng nộp: box 100, gộp trùng, <= 100 / (ảnh, lớp)
        xy = to_label(v[["x", "y"]].to_numpy())
        pred = pd.DataFrame(dict(image_filename=v.image_filename.to_numpy(), x=xy[:, 0], y=xy[:, 1], width=100.0, height=100.0,
                                 conf=v.score.to_numpy(), **{"class": v["class"].to_numpy()}))
        pred = dedup_class(pred.sort_values("conf", ascending=False, kind="stable"), a.dedup)
        return pred.groupby(["image_filename", "class"], sort=False).head(MAX_DET_PER_CLASS).reset_index(drop=True)
    if a.eval:
        v = out[out.image_filename.isin(set(images_of("val")))]
        if len(v):
            pred = to_sub(v)
            gts = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]
            gts = gts[gts.image_filename.isin(set(pred.image_filename))]
            print("pipeline cũ (detector + LoRA), riêng trên val (bộ chấm chính thức):", official_map(pred, gts))
    if a.submit:
        d = OUT / "t55_submit"; d.mkdir(parents=True, exist_ok=True)
        for tag, split in (("test_prelim", "test"), ("final", "final")):
            v = out[out.image_filename.isin(set(images_of(split)))]
            if len(v):
                sub = to_sub(v); sub.insert(0, "id", np.arange(len(sub)))
                sub.to_csv(d / f"{a.name}_{tag}.csv", index=False)
                print(f"   {tag}: {sub.image_filename.nunique()} ảnh, {len(sub)} dòng -> {d / f'{a.name}_{tag}.csv'}")
