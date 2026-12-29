"""MÔ HÌNH TẦNG 2a:  vùng ảnh 224 → patch embed 14 × 14 → 24 khối Transformer + LoRA → CLS 1536 → Head v5 (LN + Linear) → B = log p 9 lớp.

Head v5 có 9 lớp = 8 lớp Bethesda + 1 lớp NỀN (điểm detector không trùng tế bào nào). Softmax chung 9 lớp nên
    B[:, c] = log p(lớp c VÀ là tế bào),  B[:, 8] = log p(nền),  p_tb = 1 − p(nền),  p(c | tb) = p_c / p_tb.

Tên tham số (bb, scale, norm, cls, ord) giữ như checkpoint đã train:
  bb    UNI2-h + LoRA (frozen_uni2h_lora.py)
  scale vector cộng vào mọi token trước 24 khối (khởi đầu 0 = UNI2-h gốc), học cùng head
  norm  LayerNorm(1536)            cls  Linear(1536 → 9)            ord  Linear(1536 → 1): head phụ "mức nặng", chỉ dùng trong loss khi train v5
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CLASSES
from stage2.data_preparation.crop_around_nucleus import crop_nuclei, parse_view, read_image_cached
from stage2.stage_2a_uni2h_lora.frozen_uni2h_lora import (MEAN, STD, autocast, build_frozen_uni2h_with_lora, load_lora_weights)

N_CLS = len(CLASSES)                  # 8
N_OUT = N_CLS + 1                     # 9 = 8 lớp + nền
ENCODER_META_KEYS = ("views", "backbone", "rank", "hier", "obj", "obj_mlp", "bg", "nbr_mask", "nbr_dilate")


class Uni2hLoraClassifier(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        dim = backbone.num_features                                                  # 1536 (UNI2-h)
        self.bb = backbone
        self.scale = nn.Parameter(torch.zeros(1, dim))
        self.norm = nn.LayerNorm(dim)
        self.cls = nn.Linear(dim, N_OUT)
        self.ord = nn.Linear(dim, 1)

    def encode(self, x):
        """x (N, 3, 224, 224) trong [0, 1] -> z = CLS token (N, 1536)."""
        m = self.bb
        x = ((x - MEAN.to(x)) / STD.to(x)).to(m.patch_embed.proj.weight.dtype)      # chuẩn hoá màu ImageNet
        tokens = m._pos_embed(m.patch_embed(x))                                      # 256 patch 14×14 + CLS + 8 register, cộng vị trí
        tokens = tokens + self.scale[0].to(tokens.dtype)
        tokens = m.norm(m.blocks(m.norm_pre(m.patch_drop(tokens))))                  # 24 khối Transformer (có LoRA)
        return tokens[:, 0].float()                                                  # CLS

    def forward(self, x):
        """-> (logit 9 lớp, logit phụ 'mức nặng')."""
        h = self.norm(self.encode(x))
        return self.cls(h), self.ord(h).squeeze(-1)

    def head_state(self):
        """Trọng số của mọi phần TRỪ backbone (scale, norm, cls, ord)."""
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if not k.startswith("bb.")}


def log_prob_9(logits):
    """B = log-softmax 9 lớp."""
    return F.log_softmax(logits.float(), 1)


def forward_crops(model, x, dev):
    """Một lượt xuôi (CÓ gradient nếu đang train): crop -> z (CLS 1536) và B (log p 9 lớp)."""
    with autocast(dev):
        z = model.encode(x)
        logits = model.cls(model.norm(z))
    return z.float(), log_prob_9(logits)


@torch.no_grad()
def encode_nodes(model, names, xy, rows, view, dev, bs=64, desc="", images=None):
    """Chạy tầng 2a cho các nút `rows` (không gradient, không tăng cường), theo từng ảnh.
    images: dict tên ảnh -> mảng ảnh đã nạp (None = đọc qua bộ đệm .npy).
    Trả Z (len(rows), 1536) float16 và B (len(rows), 9) float32."""
    was_training = model.training; model.eval()
    Z, B = None, np.zeros((len(rows), N_OUT), np.float32); t0 = time.time()
    by_image = pd.Series(names[rows]).groupby(names[rows], sort=False).indices
    for k, (image_name, pos) in enumerate(by_image.items()):
        image = images[image_name] if images is not None else read_image_cached(image_name)
        for i in range(0, len(pos), bs):
            p = pos[i:i + bs]
            x = crop_nuclei(image, xy[rows[p]], *view).to(dev)
            z, b = forward_crops(model, x, dev)
            Z = np.zeros((len(rows), z.shape[1]), np.float16) if Z is None else Z
            Z[p] = z.cpu().numpy().astype(np.float16); B[p] = b.cpu().numpy()
        if desc and (k % 100 == 0 or k == len(by_image) - 1):
            print(f"   [{desc}] mã hoá {k + 1}/{len(by_image)} ảnh, {len(rows)} nút ({time.time() - t0:.0f}s)", flush=True)
    model.train(was_training)
    return Z, B


def build_from_checkpoint(ck, dev, train=False):
    """Dựng lại tầng 2a từ checkpoint: ck có 'views', 'backbone', 'rank', 'lora' và 'heads' (v5) hoặc 'v5heads' (đầu-cuối).
    train=True bật gradient checkpointing. Trả (backbone, model, view = (cỡ cắt, cỡ vào), meta)."""
    assert ck.get("bg") and not ck.get("hier") and not (ck.get("nbr_mask") or 0), "chỉ hỗ trợ cấu hình bản cuối: head 9 lớp có nền"
    views = ck["views"] if isinstance(ck["views"], (list, tuple)) else [ck["views"]]
    assert len(views) == 1, "bản cuối chỉ có 1 góc nhìn (ctx:224:224)"
    view_string = views[0]
    backbone = build_frozen_uni2h_with_lora(ck["backbone"], dev, ck["rank"], grad_checkpoint=train)
    model = Uni2hLoraClassifier(backbone).to(dev)
    load_lora_weights(backbone, ck["lora"])
    model.load_state_dict(ck["heads"] if "heads" in ck else ck["v5heads"], strict=False)
    meta = {k: ck.get(k) for k in ENCODER_META_KEYS}
    return backbone, model, parse_view(view_string), meta
