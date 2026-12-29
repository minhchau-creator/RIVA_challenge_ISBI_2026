"""BLOCK 5 — Backbone dùng chung UNI (ViT-L/16), FREEZE, fp16: crop 224x224 -> embedding CLS + patch token.

Chạy thử:  python src/s05_backbone.py --nodes_csv nodes_limit.csv
Kết quả:   in shape, tốc độ, bộ nhớ GPU.
Hàm dùng ở block sau:  load_uni(), embed(model, crops_uint8)  ->  cls (B, 1024), tokens (B, GRID*GRID, 1024)
  tokens = patch token 14x14 đã pool trung bình về GRID x GRID (mặc định 7x7 = 49 token) để cache nhẹ.
"""
import argparse
import time
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F

from config import UNI_DIR, WORK, GRID, VIT_IN, load_image
from s01_preprocess import stainnet_normalize
from s04_crops import make_crops, to_vit_input

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_uni(device="cuda"):
    m = timm.create_model("vit_large_patch16_224", img_size=VIT_IN, patch_size=16, init_values=1e-5,
                          num_classes=0, dynamic_img_size=True)
    m.load_state_dict(torch.load(UNI_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True), strict=True)
    m = m.half().to(device).eval()
    for p in m.parameters():
        p.requires_grad = False
    return m


@torch.no_grad()
def embed(model, crops, bs=32):
    """crops: uint8 (B, 224, 224, 3). Trả cls (B, 1024) fp16 và tokens (B, GRID*GRID, 1024) fp16 (CPU)."""
    dev = next(model.parameters()).device
    cls_out, tok_out = [], []
    for i in range(0, len(crops), bs):
        x = torch.from_numpy(np.ascontiguousarray(crops[i:i + bs])).permute(0, 3, 1, 2).float() / 255
        x = ((x - MEAN) / STD).half().to(dev)
        t = model.forward_features(x)                                   # (b, 1 + 14*14, 1024)
        cls = t[:, 0]
        p = t[:, 1:].reshape(len(x), 14, 14, -1).permute(0, 3, 1, 2)    # (b, 1024, 14, 14)
        p = F.adaptive_avg_pool2d(p.float(), GRID).half()               # (b, 1024, GRID, GRID)
        cls_out.append(cls.cpu()); tok_out.append(p.flatten(2).transpose(1, 2).cpu())
    return torch.cat(cls_out), torch.cat(tok_out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes_csv", default="nodes_limit.csv")
    ap.add_argument("--n", type=int, default=32)
    a = ap.parse_args()
    nodes = pd.read_csv(WORK / a.nodes_csv)
    f = nodes.image_filename.iloc[0]
    g = nodes[nodes.image_filename == f].head(a.n)
    img = stainnet_normalize(load_image(f))
    nar, wide, _, _ = make_crops(img, g[["x", "y"]].to_numpy())
    nar = np.stack([to_vit_input(c) for c in nar]); wide = np.stack([to_vit_input(c) for c in wide])

    t0 = time.time(); model = load_uni(); print(f"Nạp UNI: {time.time() - t0:.1f}s | tham số: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); cls_n, tok_n = embed(model, nar); cls_w, tok_w = embed(model, wide); torch.cuda.synchronize()
    dt = time.time() - t0
    print(f"{2 * len(g)} crop trong {dt:.2f}s ({2 * len(g) / dt:.0f} crop/s) | GPU đỉnh: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print("cls", tuple(cls_n.shape), cls_n.dtype, "| tokens", tuple(tok_n.shape), tok_n.dtype)
    print("có NaN:", bool(torch.isnan(tok_n.float()).any() or torch.isnan(cls_n.float()).any()))
