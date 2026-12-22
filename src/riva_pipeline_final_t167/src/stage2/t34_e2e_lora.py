"""LoRA cho UNI2-h: thêm 2 ma trận nhỏ A, B vào query và value của mọi khối attention, chỉ học phần thêm này.
UNI2-h gốc giữ nguyên. B = 0 lúc đầu nên mô hình khởi đầu trùng UNI2-h gốc.
Dùng bởi t62_mslora (train v5), t76_gnn_context, t167_e2e_train và t167_model.
"""
import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from config import SEED
from features import load_backbone


# KHỐI 1. LoRA: thêm 2 ma trận nhỏ bên cạnh lớp attention; chỉ học phần thêm này,
# UNI2-h gốc giữ nguyên.
# ---------------- LoRA cho attn.qkv gộp của timm ----------------
class LoRAQKV(nn.Module):
    """qkv đóng băng + ΔW = B·A (rank r) chỉ cộng vào lát query [0:d] và value [2d:3d]; B = 0 lúc đầu -> trùng mô hình gốc."""

    def __init__(self, base, r=2, alpha=None):
        super().__init__()
        self.base, self.d, self.scale = base, base.in_features, (alpha or 2 * r) / r
        self.lora_A = nn.ParameterDict({t: nn.Parameter(nn.init.kaiming_uniform_(torch.empty(r, self.d), a=math.sqrt(5))) for t in "qv"})
        self.lora_B = nn.ParameterDict({t: nn.Parameter(torch.zeros(self.d, r)) for t in "qv"})

    def forward(self, x):
        out = self.base(x); d = self.d
        dq, dv = ((x @ self.lora_A[t].to(x.dtype).t()) @ self.lora_B[t].to(x.dtype).t() * self.scale for t in "qv")
        return torch.cat([out[..., :d] + dq.to(out.dtype), out[..., d:2 * d], out[..., 2 * d:] + dv.to(out.dtype)], -1)


# Đánh đổi tốc độ lấy bộ nhớ: không lưu kết quả trung gian, khi cần thì tính lại.
class CkptBlock(nn.Module):
    """Gradient checkpointing cho 1 khối ViT (không lưu activation, tính lại khi backward)."""

    def __init__(self, blk):
        super().__init__()
        self.blk = blk

    def forward(self, x, *args, **kw):
        if torch.is_grad_enabled():
            return checkpoint(self.blk, x, *args, use_reentrant=False, **kw)
        return self.blk(x, *args, **kw)


# Chọn kiểu số 16 bit phù hợp với GPU.
def _amp_dtype():
    """bf16 trên GPU Ampere trở lên (RTX 30xx/40xx/50xx, A100); fp16 trên GPU cũ không có bf16 phần cứng (T4, P100 của Kaggle).
    Ép bằng biến môi trường RIVA_AMP=fp32|fp16|bf16 (fp32 = tắt autocast, chậm hơn nhưng không tràn số)."""
    import os
    forced = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}.get(os.environ.get("RIVA_AMP", "").lower())
    if forced is not None:
        return forced
    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16


AMP_DT = _amp_dtype()


# Gắn LoRA vào mọi khối của UNI2-h và khoá toàn bộ phần còn lại.
def lora_backbone(name, dev, r, ckpt=True):
    m = load_backbone(name, str(dev))
    if dev.type == "cuda":
        m = m.to(AMP_DT)                                                  # bf16 (ổn định hơn) nếu GPU hỗ trợ, ngược lại fp16
    for blk in m.blocks:
        blk.attn.qkv = LoRAQKV(blk.attn.qkv, r)
    for p in m.parameters():
        p.requires_grad = False
    for n, p in m.named_parameters():
        if "lora_" in n:
            p.data = p.data.float(); p.requires_grad = True
    if ckpt:
        m.blocks = nn.Sequential(*[CkptBlock(b) for b in m.blocks])
    return m.to(dev).eval()


# KHỐI 2. Lưu và nạp riêng trọng số LoRA (file rất nhỏ).
def _key(n):
    return n.replace(".blk.", ".")                                        # tên không phụ thuộc có CkptBlock hay không


def lora_state(m):
    return {_key(n): p.detach().cpu().clone() for n, p in m.named_parameters() if "lora_" in n}


def reset_lora(m, state=None):
    """state=None: A ngẫu nhiên, B = 0 (= UNI2-h gốc); ngược lại nạp trọng số LoRA đã lưu."""
    g = torch.Generator().manual_seed(SEED)
    for n, p in m.named_parameters():
        if "lora_" in n:
            if state is not None:
                p.data.copy_(state[_key(n)])
            elif "lora_B" in n:
                p.data.zero_()
            else:
                p.data.copy_(nn.init.kaiming_uniform_(torch.empty(p.shape), a=math.sqrt(5), generator=g))
