"""DỰNG ENCODER: UNI2-h ViT-H/14 ĐÓNG BĂNG ❄ + LoRA HỌC ĐƯỢC ●  (khối "UNI2-h ViT-H/14 ❄ + LoRA ●" của tầng 2a).

UNI2-h: ViT-H/14 học sẵn trên ảnh mô bệnh học; 24 khối Transformer, 1536 chiều, 8 register token. Mọi trọng số gốc bị khoá.
LoRA (rank 2) gắn vào phép chiếu qkv của MỌI khối attention, chỉ cộng thêm vào query và value:
    q = W_q x + (α / r) · B_q A_q x ,   v = W_v x + (α / r) · B_v A_v x ,   A: (r, 1536), B: (1536, r), α = 2r.
B = 0 lúc khởi tạo nên mô hình ban đầu trùng hệt UNI2-h gốc. Chỉ A, B được học (≈ 0,3 triệu tham số so với 681 triệu).

Vào:  tên backbone ("uni2-h", hoặc "tiny" = ViT nhỏ ngẫu nhiên chỉ để chạy thử code), thiết bị, rank.
Ra:   mô hình timm có LoRA; lưu / nạp riêng phần LoRA bằng save_lora_weights / load_lora_weights (file vài MB).
"""
import math
import os

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from config import SEED, UNI2_DIR

# Chuẩn hoá màu kiểu ImageNet: đầu vào UNI2-h cần đúng thang này.
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _amp_dtype():
    """Kiểu số 16 bit khi chạy GPU: bf16 trên GPU Ampere trở lên, fp16 trên GPU cũ (RTX 2080 Ti, T4, P100).
    Ép bằng biến môi trường RIVA_AMP=fp32|fp16|bf16."""
    forced = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}.get(os.environ.get("RIVA_AMP", "").lower())
    if forced is not None:
        return forced
    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16


AMP_DT = _amp_dtype()


def autocast(dev):
    """Ngữ cảnh tính toán 16 bit trên GPU (tắt trên CPU)."""
    return torch.autocast(dev.type, dtype=AMP_DT, enabled=dev.type == "cuda" and AMP_DT != torch.float32)


# ---------------------------------------------------------------------------------------------
# 1. Nạp UNI2-h gốc, khoá mọi trọng số
# ---------------------------------------------------------------------------------------------
def load_uni2h(name="uni2-h", device="cuda"):
    """Dựng ViT-H/14 theo cấu hình UNI2-h, nạp trọng số pytorch_model.bin (tải bằng experiments/get_uni2.py) và khoá mọi tham số."""
    import timm
    model = timm.create_model("vit_giant_patch14_224", img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5,
                  embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
                  act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True, pretrained = False)
    model.load_state_dict(torch.load(UNI2_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True), strict=True)
    model = model.to(device).eval()
    if device != "cpu":
        model = model.half()
    for p in model.parameters():
        p.requires_grad = False
    return model


# ---------------------------------------------------------------------------------------------
# 2. LoRA cho phép chiếu qkv gộp của timm
# ---------------------------------------------------------------------------------------------
class LoRAQKV(nn.Module):
    """qkv gốc (đóng băng) + ΔW = B·A chỉ cộng vào lát query [0:d] và lát value [2d:3d]; lát key giữ nguyên."""

    def __init__(self, base, r=2, alpha=None):
        super().__init__()
        self.base, self.d, self.scale = base, base.in_features, (alpha or 2 * r) / r
        self.lora_A = nn.ParameterDict({t: nn.Parameter(nn.init.kaiming_uniform_(torch.empty(r, self.d), a=math.sqrt(5))) for t in "qv"})
        self.lora_B = nn.ParameterDict({t: nn.Parameter(torch.zeros(self.d, r)) for t in "qv"})

    def forward(self, x):
        out = self.base(x); d = self.d
        dq, dv = ((x @ self.lora_A[t].to(x.dtype).t()) @ self.lora_B[t].to(x.dtype).t() * self.scale for t in "qv")
        return torch.cat([out[..., :d] + dq.to(out.dtype), out[..., d:2 * d], out[..., 2 * d:] + dv.to(out.dtype)], -1)


class CheckpointedBlock(nn.Module):
    """Gradient checkpointing cho 1 khối ViT: không lưu kết quả trung gian, tính lại khi lan truyền ngược """

    def __init__(self, blk):
        super().__init__()
        self.blk = blk

    def forward(self, x, *args, **kw):
        if torch.is_grad_enabled():
            return checkpoint(self.blk, x, *args, use_reentrant=False, **kw)
        return self.blk(x, *args, **kw)


def build_frozen_uni2h_with_lora(name, dev, rank=2, grad_checkpoint=True):
    """UNI2-h đóng băng + LoRA rank `rank` ở mọi khối; chỉ tham số LoRA có requires_grad."""
    model = load_uni2h(name, str(dev))
    if dev.type == "cuda":
        model = model.to(AMP_DT)
    for blk in model.blocks:
        blk.attn.qkv = LoRAQKV(blk.attn.qkv, rank)
    for p in model.parameters():
        p.requires_grad = False
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = p.data.float(); p.requires_grad = True                          # LoRA học ở fp32
    if grad_checkpoint:
        model.blocks = nn.Sequential(*[CheckpointedBlock(b) for b in model.blocks])
    return model.to(dev).eval()


# ---------------------------------------------------------------------------------------------
# 3. Lưu / nạp riêng trọng số LoRA
# ---------------------------------------------------------------------------------------------
def _lora_key(name):
    return name.replace(".blk.", ".")                                             


def save_lora_weights(model):
    """dict {tên: tensor} chỉ gồm các ma trận LoRA A, B."""
    return {_lora_key(n): p.detach().cpu().clone() for n, p in model.named_parameters() if "lora_" in n}


def load_lora_weights(model, state=None):
    """state = None: khởi tạo lại (A ngẫu nhiên theo SEED, B = 0 -> trùng UNI2-h gốc); ngược lại nạp trọng số đã lưu."""
    g = torch.Generator().manual_seed(SEED)
    for n, p in model.named_parameters():
        if "lora_" in n:
            if state is not None:
                p.data.copy_(state[_lora_key(n)])
            elif "lora_B" in n:
                p.data.zero_()
            else:
                p.data.copy_(nn.init.kaiming_uniform_(torch.empty(p.shape), a=math.sqrt(5), generator=g))
