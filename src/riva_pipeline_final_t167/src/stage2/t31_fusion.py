"""TẦNG 3 · mô hình hợp nhất token (dùng bởi t32 train và t33 suy luận).
  token nhân (crop 64)      -> Q
  token tế bào (crop 128)   -> K, V
  token ngữ cảnh (crop 256) -> K, V
  token xám/FFT (ResNet-18 🔥 trên crop 128: [ảnh xám, log|FFT|]) -> K, V
Mỗi nguồn: LayerNorm + Linear về d, cộng positional embedding (theo vị trí lưới) và source embedding học được.
Token rơi vào vùng pad ngoài ảnh bị che bằng key_padding_mask (K, V) và bị loại khi pool Q.
2 lớp cross-attention (Q hỏi K, V) + FFN, pool trung bình các token Q hợp lệ -> z -> MLP 8 lớp + 1 điểm thứ bậc.
Loss = focal (có class weight) + 0.5 x BCE thứ bậc (mỏ neo ORD_ANCHORS).
drop (ablation, train lại): bỏ hẳn nguồn trong {"nuc", "cell", "ctx", "fft"}; bỏ "nuc" -> Q = token tế bào.
"""
# THƯ VIỆN (mạng hợp nhất của bản cũ; bản cuối chỉ mượn vài hàm loss và F1)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import GRID, ORD_TARGET, CLASSES
from features import gray_fft

N_CLS = len(CLASSES)


# Khối cross-attention: vùng nhân 'hỏi' vùng xung quanh.
class CrossBlock(nn.Module):
    def __init__(self, d, heads, drop=0.1):
        super().__init__()
        self.ln_q, self.ln_kv, self.ln_f = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))

    def forward(self, q, kv, kv_pad):
        q = q + self.attn(self.ln_q(q), self.ln_kv(kv), self.ln_kv(kv), key_padding_mask=kv_pad, need_weights=False)[0]
        return q + self.ffn(self.ln_f(q))


# Mạng hợp nhất 3 cỡ crop.
class FusionNet(nn.Module):
    def __init__(self, D, d=384, heads=8, layers=2, grid=GRID, pretrained_cnn=True, drop=0.1, n_out=N_CLS, drop_src=()):
        super().__init__()
        self.drop_src = set(drop_src)
        assert not {"cell", "ctx", "fft"} <= self.drop_src, "phải giữ ít nhất 1 nguồn K, V"
        import torchvision
        g2 = grid * grid
        self.proj = nn.ModuleList([nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d)) for _ in range(3)])   # nhân, tế bào, ngữ cảnh
        self.pos = nn.ParameterList([nn.Parameter(torch.randn(g2, d) * 0.02) for _ in range(3)] + [nn.Parameter(torch.randn(16, d) * 0.02)])
        self.src = nn.Parameter(torch.randn(4, d) * 0.02)                                                  # source embedding
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained_cnn else None)
        c1 = nn.Conv2d(2, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            c1.weight.copy_(r.conv1.weight.mean(1, keepdim=True).repeat(1, 2, 1, 1))
        self.cnn = nn.Sequential(c1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)  # 128 -> 4 x 4 x 512
        self.cnn_proj = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, d))
        self.blocks = nn.ModuleList([CrossBlock(d, heads, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, n_out))   # n_out = 9: thêm lớp 'không nhãn'
        self.ord = nn.Linear(d, 1)

    def forward(self, tok_n, val_n, tok_c, val_c, tok_x, val_x, crop128):
        c = self.proj[1](tok_c) + self.pos[1] + self.src[1]
        if "nuc" in self.drop_src:
            q, val_q = c, val_c
        else:
            q, val_q = self.proj[0](tok_n) + self.pos[0] + self.src[0], val_n
        kv, pad = [], []
        if "cell" not in self.drop_src:
            kv.append(c); pad.append(~val_c)
        if "ctx" not in self.drop_src:
            kv.append(self.proj[2](tok_x) + self.pos[2] + self.src[2]); pad.append(~val_x)
        if "fft" not in self.drop_src:
            r = self.cnn(gray_fft(crop128)).flatten(2).transpose(1, 2)             # (B, 16, 512)
            kv.append(self.cnn_proj(r) + self.pos[3] + self.src[3]); pad.append(torch.zeros(len(r), r.shape[1], dtype=torch.bool, device=r.device))
        kv, pad = torch.cat(kv, 1), torch.cat(pad, 1)
        for b in self.blocks:
            q = b(q, kv, pad)
        w = val_q.float().unsqueeze(-1)
        z = self.norm((q * w).sum(1) / w.sum(1).clamp(min=1))
        return z, self.head(z), self.ord(z).squeeze(-1)


# Loss tập trung vào mẫu khó, có tính thứ bậc mức độ nặng.
def focal_ordinal_loss(logits, ord_logit, y, class_w=None, gamma=2.0, ord_w=0.5, sample_w=None):
    """focal (có class weight) + ord_w x BCE thứ bậc. sample_w: trọng số từng mẫu (tầng 4 dùng)."""
    logp = F.log_softmax(logits.float(), 1)
    lp = logp.gather(1, y[:, None]).squeeze(1)
    foc = -((1 - lp.exp()) ** gamma) * lp
    if class_w is not None:
        foc = foc * class_w[y]
    lab = y < len(ORD_TARGET)                                          # lớp 'không nhãn' không có mỏ neo thứ bậc
    tgt = torch.as_tensor(ORD_TARGET, device=y.device)[y.clamp(max=len(ORD_TARGET) - 1)]
    bce = F.binary_cross_entropy_with_logits(ord_logit.float(), tgt, reduction="none") * lab
    loss = foc + ord_w * bce
    if sample_w is not None:
        return (loss * sample_w).sum() / sample_w.sum().clamp(min=1e-6)
    return loss.mean()


# Trọng số lớp: lớp hiếm được coi trọng hơn.
def class_weights(labels, power, n=N_CLS):
    cnt = np.bincount(labels, minlength=n).astype(np.float64) + 1
    w = (cnt / cnt.mean()) ** (-power)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


# F1 trung bình các lớp.
def macro_f1(y, pred):
    """macro-F1 trên các lớp có mặt trong y (8 lớp, hoặc 9 lớp khi có 'không nhãn')."""
    f1 = []
    for c in np.unique(y):
        tp = np.sum((pred == c) & (y == c)); fp = np.sum((pred == c) & (y != c)); fn = np.sum((pred != c) & (y == c))
        if tp + fn == 0:
            continue
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f1)) if f1 else 0.0
