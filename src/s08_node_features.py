"""BLOCK 8 — Cache node feature cho MỌI node (kể cả y = -1) của từng ảnh:
   node feature = [embedding CLS của backbone (freeze) || xác suất out-of-fold của giai đoạn 1]  (1024 + 8).
- Ảnh thuộc fold f: dùng mô hình giai đoạn 1 của fold f (mô hình chưa thấy ảnh này) -> xác suất OOF.
- Ảnh val hold-out (fold = -1): trung bình xác suất của mọi mô hình fold.
- Có thể cache nhiều biến thể flip/xoay (--variants 0 1 2 ... 7). Mặc định chỉ biến thể 0 (mỗi biến thể tốn thêm 1 lần chạy backbone).
Chạy:  python src/s08_node_features.py                         (toàn bộ, nặng: có thể vài giờ)
       python src/s08_node_features.py --nodes_csv nodes_limit.csv --stage1 stage1_limit --out_name node_feats_limit --limit_images 40
Kết quả: preprocessed_data/pipeline_ver1/<out_name>/<ảnh>.npz  (xy, y_label, det_score, source, fold, emb, prob, variants)
Có thể chạy lại: ảnh đã có file thì bỏ qua.
Hàm dùng ở run_inference:  compute_node_feats(uni, enc_models, img_stain, xy, variants)
"""
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from config import WORK, N_FOLDS, NUM_CLASSES, load_image
from s01_preprocess import stainnet_normalize, dihedral_img
from s04_crops import make_crops, to_vit_input, token_valid
from s05_backbone import load_uni, embed
from s07_stage1_encoder import CellEncoder


@torch.no_grad()
def enc_probs(enc_models, tn, tw, nv, wv, dev="cuda"):
    """Trung bình xác suất của các mô hình giai đoạn 1. tn/tw: (B, 49, 1024) fp16 CPU."""
    ps = []
    for m in enc_models:
        m.eval()
        ps.append(F.softmax(m(tn.float().to(dev), tw.float().to(dev), torch.from_numpy(nv).to(dev), torch.from_numpy(wv).to(dev))[1], -1).cpu())
    return torch.stack(ps).mean(0).numpy()


def compute_node_feats(uni, enc_models, img, xy, variants=(0,), bs=32):
    """img: uint8 (H, W, 3) đã StainNet. xy: (N, 2). Trả emb (N, V, 1024) fp16 và prob (N, V, 8) float32."""
    nar, wide, nv, wv = make_crops(img, xy)
    emb, prob = [], []
    for v in variants:
        N = [to_vit_input(dihedral_img(c, v)) for c in nar]; W = [to_vit_input(dihedral_img(c, v)) for c in wide]
        NV = np.stack([token_valid(dihedral_img(m[..., None], v)[..., 0]) for m in nv])
        WV = np.stack([token_valid(dihedral_img(m[..., None], v)[..., 0]) for m in wv])
        cls_n, tn = embed(uni, np.stack(N), bs); _, tw = embed(uni, np.stack(W), bs)
        emb.append(cls_n.numpy()); prob.append(enc_probs(enc_models, tn, tw, NV, WV))
    return np.stack(emb, 1).astype(np.float16), np.stack(prob, 1).astype(np.float32)


def load_enc_models(stage1_name, folds=range(N_FOLDS), dev="cuda"):
    models = {}
    for f in folds:
        p = WORK / stage1_name / f"fold{f}.pt"
        if p.exists():
            m = CellEncoder().to(dev); m.load_state_dict(torch.load(p, map_location=dev)); models[f] = m.eval()
    return models


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes_csv", default="nodes.csv")
    ap.add_argument("--stage1", default="stage1")
    ap.add_argument("--out_name", default="node_feats")
    ap.add_argument("--variants", type=int, nargs="+", default=[0])
    ap.add_argument("--limit_images", type=int, default=0)
    a = ap.parse_args()

    nodes = pd.read_csv(WORK / a.nodes_csv)
    names = sorted(nodes.image_filename.unique())
    if a.limit_images:
        names = names[:a.limit_images]
    enc = load_enc_models(a.stage1)
    print("Mô hình giai đoạn 1 đã nạp cho fold:", sorted(enc))
    out = WORK / a.out_name; out.mkdir(parents=True, exist_ok=True)
    uni = load_uni()
    for f in tqdm(names):
        p = out / (f[:-4] + ".npz")
        if p.exists():
            continue
        g = nodes[nodes.image_filename == f].reset_index(drop=True)
        fold = int(g.fold.iloc[0])
        models = [enc[fold]] if fold >= 0 and fold in enc else list(enc.values())
        img = stainnet_normalize(load_image(f))
        emb, prob = compute_node_feats(uni, models, img, g[["x", "y"]].to_numpy(), a.variants)
        np.savez(p, node_id=g.node_id.to_numpy(), xy=g[["x", "y"]].to_numpy().astype(np.float32), y_label=g.y_label.to_numpy(),
                 det_score=g.det_score.to_numpy().astype(np.float32), source=(g.source == "gt_added").to_numpy().astype(np.uint8),
                 fold=fold, emb=emb, prob=prob, variants=np.array(a.variants))
    print("Đã lưu node feature tại", out)
