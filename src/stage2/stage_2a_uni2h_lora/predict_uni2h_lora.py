"""CHẠY TẦNG 2a (v5) ĐÃ TRAIN TRÊN CÁC NÚT -> file pred_<tên>.csv.

Mỗi nút: crop 224 -> UNI2-h + LoRA -> head v5 -> xác suất chung 9 lớp, trung bình qua các fold được chọn, rồi ghi
    plab = p_tb = Σ_c p(c, tb)          logit_c = log p(c | tb) = log (p(c, tb) / p_tb)
--oof : ảnh train chỉ chạy qua model của fold CHƯA thấy ảnh đó (dự đoán out-of-fold), giữ mọi detection (trừ điểm GT thêm vào).

Vào:  <WORK>/<save>/fold{f}.pt, <WORK>/<nodes> (nodes.csv: detection RT-DETR; nodes_top1.csv: điểm Co-DETR)
Ra:   <WORK>/stage4/pred_<pred_name>.csv
Chạy: python -u src/stage2/stage_2a_uni2h_lora/predict_uni2h_lora.py --save ms_bg --oof --pred_name MS_bg_oofall --splits train
      python -u src/stage2/stage_2a_uni2h_lora/predict_uni2h_lora.py --save ms_bgT1 --nodes nodes_top1.csv --pred_name MS_bgT1_f0 --splits val test --folds 0
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import WORK, N_FOLDS   # noqa: E402
from stage2.data_preparation.crop_around_nucleus import crop_nuclei, parse_view, read_image_cached   # noqa: E402
from stage2.stage_2a_uni2h_lora.prediction_files import PRED_DIR   # noqa: E402
from stage2.stage_2a_uni2h_lora.frozen_uni2h_lora import autocast, build_frozen_uni2h_with_lora, load_lora_weights   # noqa: E402
from stage2.stage_2a_uni2h_lora.uni2h_lora_classifier import N_CLS, Uni2hLoraClassifier, log_prob_9   # noqa: E402


@torch.no_grad()
def predict_image(model, image, xy, view, dev, bs=64):
    """Một ảnh: xác suất chung p(lớp c, là tế bào), mảng (len(xy), 8). Tổng 8 cột = p_tb."""
    P = []
    for i in range(0, len(xy), bs):
        with autocast(dev):
            logits, _ = model(crop_nuclei(image, xy[i:i + bs], *view).to(dev))
        P.append(log_prob_9(logits)[:, :N_CLS].exp().cpu().numpy())
    return np.concatenate(P) if P else np.zeros((0, N_CLS), np.float32)


def load_v5_folds(save, folds, dev):
    """Một backbone UNI2-h dùng chung + danh sách checkpoint fold (đổi fold = nạp lại LoRA và head)."""
    cks = [torch.load(WORK / save / f"fold{f}.pt", map_location="cpu", weights_only=False) for f in folds]
    c0 = cks[0]
    assert c0.get("bg") and not c0.get("hier"), "chỉ hỗ trợ v5 có lớp nền"
    backbone = build_frozen_uni2h_with_lora(c0["backbone"], dev, c0["rank"], grad_checkpoint=False)
    model = Uni2hLoraClassifier(backbone).to(dev).eval()
    views = c0["views"] if isinstance(c0["views"], (list, tuple)) else [c0["views"]]
    return backbone, model, parse_view(views[0]), cks


def set_fold(backbone, model, ck):
    load_lora_weights(backbone, ck["lora"]); model.load_state_dict(ck["heads"], strict=False); model.eval()


def main(a, dev):
    folds = list(a.folds or range(N_FOLDS))
    backbone, model, view, cks = load_v5_folds(a.save, folds, dev)

    # Bước 1: chọn nút cần dự đoán.
    nodes = pd.read_csv(WORK / a.nodes)
    nodes = nodes[nodes.split.isin(a.splits) & ((nodes.det_score >= a.min_det) | (nodes.source == "gt_added"))].reset_index(drop=True)
    if os.environ.get("RIVA_FOLD_MAP") and "fold" in nodes:                          # fold ảnh train theo đúng cách chia lúc train model
        fold_map = json.load(open(os.environ["RIVA_FOLD_MAP"]))
        nodes["fold"] = [fold_map.get(n, -1) if sp == "train" else -1 for n, sp in zip(nodes.image_filename, nodes.split)]
        print(f"RIVA_FOLD_MAP: fold nút train theo {os.environ['RIVA_FOLD_MAP']}", flush=True)
    if a.oof:
        if cks[0].get("trainval"):
            raise SystemExit("--oof không dùng được với model --trainval")
        nodes = nodes[~nodes.split.eq("train") | (nodes.source != "gt_added")].reset_index(drop=True)
        print(f"--oof: {int(nodes.split.eq('train').sum())} detection train (mỗi detection chỉ qua model fold của nó)")
    node_fold = nodes.fold.to_numpy() if "fold" in nodes else np.full(len(nodes), -1)

    # Bước 2: chạy từng fold, cộng dồn xác suất chung.
    P, count = np.zeros((len(nodes), N_CLS)), np.zeros(len(nodes))
    xy = nodes[["x", "y"]].to_numpy()
    for fold_id, ck in zip(folds, cks):
        set_fold(backbone, model, ck)
        for image_name, rows in tqdm(nodes.groupby("image_filename").indices.items(), desc=f"fold model {fold_id} (bước {ck['step']})"):
            if a.oof:                                                                 # ảnh train của fold khác -> bỏ qua model này
                rows = rows[(node_fold[rows] < 0) | (node_fold[rows] == fold_id)]
                if not len(rows):
                    continue
            count[rows] += 1
            P[rows] += predict_image(model, read_image_cached(image_name), xy[rows], view, dev, a.eval_bs)

    # Bước 3: trung bình -> p_tb và p(c | tb), ghi file.
    P /= np.clip(count[:, None], 1, None)
    ptb = P.sum(1)
    P = P / np.clip(ptb[:, None], 1e-8, None)
    d = nodes[["node_id", "image_filename", "split", "x", "y", "det_score"]].copy()
    d["source_gt"] = nodes.source.eq("gt_added").to_numpy(); d["y_label"] = nodes.y_label.to_numpy(); d["ord"] = 0.0; d["plab"] = ptb; d["fold"] = node_fold
    d = d.join(pd.DataFrame(np.log(P + 1e-8), columns=[f"logit_{c}" for c in range(N_CLS)]))
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out = PRED_DIR / f"pred_{a.pred_name}.csv"; d.to_csv(out, index=False, float_format="%.5f")
    print(f"{d.image_filename.nunique()} ảnh, {len(d)} nút ({len(cks)} fold) -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default="ms_bg"); ap.add_argument("--pred_name", required=True)
    ap.add_argument("--nodes", default="nodes.csv"); ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--folds", type=int, nargs="*", default=[]); ap.add_argument("--min_det", type=float, default=0.01)
    ap.add_argument("--oof", action="store_true", help="ảnh train: mỗi detection chỉ qua model fold chưa thấy ảnh đó")
    ap.add_argument("--eval_bs", type=int, default=64); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    main(a, torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu"))
