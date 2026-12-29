"""TẦNG 2c · KHỐI HIỆU CHỈNH XÁC SUẤT  (khung "Khối hiệu chỉnh xác suất" của sơ đồ kiến trúc; head của thầy).

Đầu vào cho mỗi nút (N nút):
  NC  (11)  NuClick đã chuẩn hoá  ┐
  C   (2)   [logit p_tb, logit det] / 4                     ┘ -> Confidence head -> ĉ -> cổng g = σ((σ(ĉ) − θ) / 0,05)
  M   (154) hình thái Tier66 + NuClick SO TRONG ẢNH         -> Linear(M) × g          (chỉ tin hình thái khi click trúng nhân)
  R   (95)  [z_P − TB ảnh 64 | log p − TB ảnh 9 | A 5 | ý kiến v5 17]  -> Linear + GELU
  B   (9)   log p 9 lớp của head v5 (tầng 2a)
Tính:
  h  = GELU(Linear(LayerNorm([h_z | Linear(M)·g | C | GELU(Linear(R))])))       (Dropout 0,3)
  Δ  = 2 · tanh(Linear(h) / 2)                 phần cộng thêm BỊ CHẶN |Δ| ≤ 2; lớp ra khởi tạo 0 -> lúc đầu Δ = 0 (đúng bằng v5)
  ℓ  = (B + Δ) / T + β · log π + b             khối điều chỉnh phân bố: nhiệt độ T, trọng số prior β, độ lệch b (học được)
  q  = p(lớp | tế bào) = softmax(ℓ[:, :8]) ;   Q = [p_tb(v5) · q | p_nền(v5)]   (head chỉ đổi "lớp nào", p_tb giữ của v5)
h_z: nhánh z tuyệt đối của thiết kế gốc; bản cuối luôn đưa vào 0 nên h_z là một vector hằng (học được). Giữ để khớp checkpoint.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ANN_DIR, CLASSES

N_CLS = len(CLASSES)          # 8 lớp Bethesda
BG = N_CLS                    # cột "nền" trong 9 lớp
OPINION_DIM = 2 * N_CLS + 1   # 17 = ý kiến v5


# ---------------------------------------------------------------------------------------------
# 1. Ý kiến v5 và logit p_tb (biến đổi cố định, không tham số)
# ---------------------------------------------------------------------------------------------
def v5_opinion(B):
    """17 số = [clip(B, −12, 0) (9) | log p(c | tb) chặn [−12, 0] (8)] / 4.  B: tensor (có gradient) hoặc numpy."""
    if torch.is_tensor(B):
        P = B.exp()
        cell = P[:, :BG].sum(1, keepdim=True).clamp(min=1e-8)
        log_pc = (torch.log(P[:, :BG].clamp(min=1e-12)) - torch.log(cell)).clamp(-12, 0)
        return torch.cat([B.clamp(-12, 0), log_pc], 1) / 4.0
    e = np.exp(B - B.max(1, keepdims=True)); P = e / e.sum(1, keepdims=True)
    cell = np.clip(P[:, :BG].sum(1, keepdims=True), 1e-8, None)
    log_pc = np.clip(np.log(np.clip(P[:, :BG], 1e-12, None)) - np.log(cell), -12, 0)
    return (np.concatenate([np.clip(B, -12, 0), log_pc], 1) / 4.0).astype(np.float32)


def cell_logit(B):
    """logit p_tb = logit(1 − p_nền). B: tensor hoặc numpy."""
    if torch.is_tensor(B):
        return torch.logit((1 - B[:, BG].exp()).clamp(1e-6, 1 - 1e-6))
    p = np.clip(1 - np.exp(B[:, BG]), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).astype(np.float32)


def det_logit(det_score):
    det = np.clip(np.asarray(det_score, np.float64), 1e-6, 1 - 1e-6)
    return np.log(det / (1 - det)).astype(np.float32)


def head_inputs(R78, B, ldet):
    """Ghép đầu vào cố định (numpy, lúc dự đoán): R = [R78 | ý kiến v5], C = [logit p_tb, logit det] / 4."""
    R = np.concatenate([R78, v5_opinion(B)], 1).astype(np.float32)
    C = (np.stack([cell_logit(B), ldet], 1) / 4).astype(np.float32)
    return R, C


def class_log_prior(dev):
    """log π: log tần suất 8 lớp trên nhãn train, cột nền = 0."""
    ann = pd.read_csv(ANN_DIR / "train.csv")
    counts = np.bincount(ann["class"].astype(int), minlength=N_CLS).astype(float)
    return torch.as_tensor(np.append(np.log(counts / counts.sum()), 0.0), dtype=torch.float32, device=dev)


# ---------------------------------------------------------------------------------------------
# 2. Mạng
# ---------------------------------------------------------------------------------------------
# Tên tham số trong các checkpoint đã train (bản T156 / T167) -> tên mới.
LEGACY_NAMES = {"z": "z_branch", "conf": "confidence_head", "theta": "gate_threshold", "m": "m_branch", "r": "r_branch",
                "mix": "fusion", "out": "delta_out", "proj": "supcon_proj", "T_log": "log_temperature", "beta": "prior_weight", "b": "class_bias"}


class CalibrationHead(nn.Module):
    def __init__(self, dz=64, dm=154, dc=2, dr=95, d=256, fuse="concat", drop=0.3, clip=2.0, **unused):
        super().__init__()
        assert fuse == "concat", "bản cuối dùng hợp nhất concat"
        self.dz, self.clip = dz, clip
        # (thứ tự tạo lớp giữ như bản đã train để khởi tạo ngẫu nhiên giống hệt)
        self.z_branch = nn.Sequential(nn.LayerNorm(dz), nn.Linear(dz, d), nn.GELU(), nn.Dropout(drop))       # h_z (đầu vào luôn 0)
        self.confidence_head = nn.Sequential(nn.Linear(11 + dc, 64), nn.GELU(), nn.Linear(64, 1))             # [NC | C] -> ĉ
        self.gate_threshold = nn.Parameter(torch.tensor(0.5))                                                  # θ
        self.m_branch = nn.Linear(dm, d)                                                                       # Linear(M)
        self.r_branch = nn.Sequential(nn.Linear(dr, d), nn.GELU())                                             # Linear + GELU(R)
        n_in = 3 * d + dc
        self.fusion = nn.Sequential(nn.LayerNorm(n_in), nn.Linear(n_in, d), nn.GELU(), nn.Dropout(drop))      # ghép -> LN -> Linear -> GELU
        self.delta_out = nn.Linear(d, N_CLS + 1)                                                               # -> Δ (9 lớp)
        nn.init.zeros_(self.delta_out.weight); nn.init.zeros_(self.delta_out.bias)
        self.supcon_proj = nn.Linear(d, 128)                                                                   # embedding cho loss SupCon
        self.log_temperature = nn.Parameter(torch.zeros(1))                                                    # log T
        self.prior_weight = nn.Parameter(torch.zeros(1))                                                       # β
        self.class_bias = nn.Parameter(torch.zeros(N_CLS + 1))                                                 # b

    def forward(self, m, nc, c, r, base, log_prior, z=None):
        """m (N, 154), nc (N, 11), c (N, 2), r (N, 95), base = B (N, 9), log_prior (9,).
        Trả (ℓ logit cuối 9 lớp, ĉ logit Confidence, g cổng, e embedding SupCon đã chuẩn hoá, Δ)."""
        z = torch.zeros(len(m), self.dz, device=m.device, dtype=m.dtype) if z is None else z
        conf_logit = self.confidence_head(torch.cat([nc, c], 1)).squeeze(1)                                   # ĉ
        gate = torch.sigmoid((torch.sigmoid(conf_logit) - self.gate_threshold) / 0.05)                         # g
        h_m = gate[:, None] * self.m_branch(m)
        h = self.fusion(torch.cat([self.z_branch(z), h_m, c, self.r_branch(r)], 1))
        delta = self.delta_out(h)
        if self.clip:
            delta = self.clip * torch.tanh(delta / self.clip)                                                  # Δ = 2 · tanh(· / 2)
        logits = (base + delta) / torch.exp(self.log_temperature) + self.prior_weight * log_prior + self.class_bias
        return logits, conf_logit, gate, F.normalize(self.supcon_proj(h), dim=1), delta

    def load_state_dict(self, state, strict=True, **kw):
        """Nhận cả checkpoint mới lẫn checkpoint cũ (tên tham số z, conf, theta, ...)."""
        renamed = {}
        for key, value in state.items():
            first, dot, rest = key.partition(".")
            renamed[LEGACY_NAMES.get(first, first) + dot + rest] = value
        return super().load_state_dict(renamed, strict, **kw)


# ---------------------------------------------------------------------------------------------
# 3. Chạy khối hiệu chỉnh và ghép xác suất
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def run_head(head, M, NC, C, R, B, log_prior, dev, bs=4096):
    """Chạy theo lô (không gradient) trên mảng numpy -> ℓ (N, 9)."""
    was_training = head.training; head.eval(); out = []
    t = lambda x, j: torch.as_tensor(np.asarray(x[j], np.float32), device=dev)
    for i in range(0, len(B), bs):
        j = slice(i, i + bs)
        out.append(head(t(M, j), t(NC, j), t(C, j), t(R, j), t(B, j), log_prior)[0].float().cpu().numpy())
    head.train(was_training)
    return np.concatenate(out)


def compose_q(logits, B):
    """Q (N, 9) = [p_tb(v5) · q(c | tb) | p_nền(v5)],  q = softmax(ℓ[:, :8]) của khối hiệu chỉnh."""
    e = np.exp(B - B.max(1, keepdims=True)); P5 = e / e.sum(1, keepdims=True)
    L = logits[:, :N_CLS]; e = np.exp(L - L.max(1, keepdims=True)); q = e / e.sum(1, keepdims=True)
    return np.concatenate([(1 - P5[:, BG])[:, None] * q, P5[:, BG:BG + 1]], 1)
