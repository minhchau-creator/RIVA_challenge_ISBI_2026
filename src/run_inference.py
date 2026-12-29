"""CHẠY CẢ PIPELINE: 1 ảnh vào -> ảnh có nhãn (overlay) + CSV dự đoán ra.
   ảnh -> StainNet -> RT-DETR (tâm tế bào + det_score) -> crop hẹp/rộng -> UNI -> giai đoạn 1 (xác suất, trung bình các fold)
       -> đồ thị kNN -> GNN giai đoạn 2 (trung bình các fold) -> conf = det_score x p(lớp), NILM + log 4 -> overlay + CSV

Chạy:  python src/run_inference.py --image ASCH_1_1.png --gnn gatv2
       python src/run_inference.py --image /duong/dan/anh_bat_ky.png --gnn none --thr 0.1
Cần có sẵn: detector (s02), mô hình giai đoạn 1 (s07), mô hình giai đoạn 2 của biến thể --gnn (s11).
Kết quả: outputs/pipeline_ver1/run_inference/<ảnh>_pred.csv, <ảnh>_overlay.png
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

from config import WORK, OUT, N_FOLDS, NUM_CLASSES, load_annotations, image_path
from s01_preprocess import stainnet_normalize, dihedral_xy
from s05_backbone import load_uni
from s08_node_features import compute_node_feats, load_enc_models
from s09_graph import build_knn
from s10_gnn_models import GNNNet
from s12_postprocess import logits_to_predictions, to_submission, draw_overlay, evaluate, LCOLS


def detect(ckpt, img_path, imgsz=1024, conf=0.05, max_det=300):
    from ultralytics import RTDETR
    r = RTDETR(ckpt).predict(str(img_path), imgsz=imgsz, conf=conf, max_det=max_det, device=0, verbose=False)[0]
    b = r.boxes.xywh.cpu().numpy()
    return b[:, :2].astype(np.float32), r.boxes.conf.cpu().numpy().astype(np.float32)


@torch.no_grad()
def run(a):
    path = Path(a.image) if Path(a.image).exists() else image_path(a.image)
    name = path.name
    img_raw = np.asarray(Image.open(path).convert("RGB"))

    xy, det = detect(a.detector, path, a.imgsz, a.det_conf)
    print(f"Detector: {len(xy)} tế bào (conf >= {a.det_conf})")
    img = stainnet_normalize(img_raw)

    enc = load_enc_models(a.stage1)
    uni = load_uni()
    emb, prob = compute_node_feats(uni, list(enc.values()), img, xy, a.variants)       # (N, V, 1024), (N, V, 8)

    nets = []
    for f in range(N_FOLDS):
        p = WORK / "stage2" / f"{a.gnn}_fold{f}.pt"
        if p.exists():
            n = GNNNet(a.gnn).cuda(); n.load_state_dict(torch.load(p)); nets.append(n.eval())
    print(f"Mô hình giai đoạn 2 ({a.gnn}): {len(nets)} fold")
    logits = []
    for vi, v in enumerate(a.variants):                                                # TTA nếu nhiều biến thể
        nbr, nmask, ef = build_knn(dihedral_xy(xy, v, img.shape[0]), 8)
        x = torch.cat([torch.from_numpy(emb[:, vi].astype(np.float32)), torch.from_numpy(prob[:, vi])], 1).cuda()
        for n in nets:
            logits.append(n(x, nbr.cuda(), nmask.cuda(), ef.cuda()).float().cpu())
    logits = torch.stack(logits).mean(0).numpy()

    df = pd.DataFrame({"image_filename": name, "x": xy[:, 0], "y": xy[:, 1], "det_score": det})
    for c in range(NUM_CLASSES):
        df[f"l{c}"] = logits[:, c]
    pred = logits_to_predictions(df, a.nilm_mult, a.thr)
    d = OUT / "run_inference"; d.mkdir(parents=True, exist_ok=True)
    to_submission(pred).to_csv(d / f"{path.stem}_pred.csv", index=False)
    draw_overlay(name, pred, d / f"{path.stem}_overlay.png", img=img_raw)
    print(f"{len(pred)} dự đoán (conf >= {a.thr}); phân bố lớp:", pred["class"].value_counts().sort_index().to_dict())
    ann = load_annotations(); ann = ann[ann.image_filename == name]
    if len(ann):
        print("Ảnh này có GT -> chấm:", {k: round(float(v), 3) for k, v in evaluate(pred, ann).items()})
    print("Đã lưu", d / f"{path.stem}_overlay.png", "và", d / f"{path.stem}_pred.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="tên ảnh trong data/ hoặc đường dẫn ảnh bất kỳ")
    ap.add_argument("--gnn", default="gatv2", choices=["none", "gcn", "sage", "gatv2", "edgeconv"])
    ap.add_argument("--detector", default=str(WORK / "detector_runs/rtdetr/weights/best.pt"))
    ap.add_argument("--stage1", default="stage1")
    ap.add_argument("--variants", type=int, nargs="+", default=[0], help="0..7; nhiều biến thể = test-time augmentation")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--det_conf", type=float, default=0.05)
    ap.add_argument("--thr", type=float, default=0.05)
    ap.add_argument("--nilm_mult", type=float, default=4.0)
    run(ap.parse_args())
