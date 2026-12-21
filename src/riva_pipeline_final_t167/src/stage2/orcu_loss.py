"""ORCU (ORdinal loss for Calibration and Unimodality) — Kim, Chung, Jang, "Ordinal-Aware Calibration for Ordinal Classification"
(arXiv 2410.15658; code gốc: github.com/labhai/ORCU). Cài lại theo Eq. (1)–(6) của bài, CHỈNH cho nhãn RIVA:

  Bài gốc: C lớp nằm trọn trên MỘT thang.  L_ORCU = L_SoftCE + L_LBE
    (1) nhãn mềm SORD: y'_k = softmax_k(−φ(y, k)), φ(y, k) = (y − k)²  (khoảng cách bình phương — tốt nhất trong bài)
    (3) khe có hướng giữa 2 logit liền kề:  r_k = z_k − z_{k+1} nếu k < y ;  r_k = z_{k+1} − z_k nếu k ≥ y   (r ≤ 0 <=> đúng chiều một đỉnh)
    (5) log-barrier mở rộng:  Î(r) = −(1/s)·log(−r) nếu r ≤ −1/s² ;  s·r − (1/s)·log(1/s²) + 1/s nếu ngược lại   (s = 3.0 cho ảnh)
    (4) L_LBE = Σ_k Î(r_k)     (6) L_ORCU = L_SoftCE + L_LBE ;  trung bình theo mẫu.

  RIVA: 8 lớp Bethesda + lớp NỀN (head 9 lớp của v5) KHÔNG cùng một thang. Thang mức độ (theo ORD_ANCHORS của config):
      NILM < ASCUS < LSIL < ASCH < HSIL < SCC          (CHAIN, 6 lớp)
  ENDO, INFL (lành tính, không phải biểu mô vảy) và NỀN nằm NGOÀI thang -> giữ CE one-hot như cũ.
  Mẫu có nhãn trên thang: mục tiêu = SORD trên 6 lớp của thang (0 ở ENDO / INFL / NỀN); L_LBE tính trên 5 khe liền kề của 6 logit thang.
  Softmax vẫn chung 9 lớp (logit lớp ngoài thang chỉ chịu kéo xuống bởi SoftCE như CE thường).
  Nhãn mềm theo IoU của v5 (--bg: q · lớp GT + (1 − q) · nền) vẫn dùng được: tgt = q · SORD + (1 − q) · nền.
"""
# THƯ VIỆN (loss có thứ bậc, thí nghiệm, bản cuối không dùng)
import math

import torch
import torch.nn.functional as F

try:
    from config import CLASSES, ORD_ANCHORS
except ImportError:                                                         # chạy test độc lập
    CLASSES = ["NILM", "ENDO", "INFL", "ASCUS", "LSIL", "HSIL", "ASCH", "SCC"]
    ORD_ANCHORS = {"NILM": 0.0, "ENDO": 0.05, "INFL": 0.25, "ASCUS": 0.60, "LSIL": 0.85, "ASCH": 0.90, "HSIL": 0.95, "SCC": 1.00}

CHAIN_NAMES = ["NILM", "ASCUS", "LSIL", "ASCH", "HSIL", "SCC"]
assert all(ORD_ANCHORS[a] < ORD_ANCHORS[b] for a, b in zip(CHAIN_NAMES, CHAIN_NAMES[1:])), "thang phải khớp ORD_ANCHORS"
CHAIN = [CLASSES.index(c) for c in CHAIN_NAMES]                             # chỉ số lớp (theo CLASSES) theo thứ tự thang


# Hàm phạt trơn.
def lbe(r, s=3.0):
    """Eq. (5): log-barrier mở rộng, liên tục và khả vi tại r = −1/s²; độ dốc tối đa s."""
    t = -1.0 / s ** 2
    inner = -torch.log((-r).clamp(min=1e-12)) / s
    outer = s * r - math.log(1.0 / s ** 2) / s + 1.0 / s
    return torch.where(r <= t, inner, outer)


# Vị trí mỗi lớp trên thang mức độ.
def chain_rank(n_out):
    """(n_out,) hạng trên thang của mỗi lớp, −1 nếu ngoài thang."""
    rk = torch.full((n_out,), -1, dtype=torch.long)
    rk[CHAIN] = torch.arange(len(CHAIN))
    return rk


# Nhãn mềm theo thang.
def sord_targets(n_out, phi_scale=1.0):
    """(n_out, n_out): hàng c = phân bố mục tiêu khi nhãn là c. Lớp trên thang -> SORD Eq. (1) trên CHAIN; lớp ngoài thang -> one-hot.
    phi_scale chia φ (1.0 = đúng bài; > 1 = mềm hơn)."""
    T = torch.eye(n_out)
    pos = torch.arange(len(CHAIN), dtype=torch.float32)
    for i, c in enumerate(CHAIN):
        row = torch.zeros(n_out); row[CHAIN] = torch.softmax(-(pos - i) ** 2 / phi_scale, 0); T[c] = row
    return T


# Loss ORCU.
def orcu_loss(logits, y, weight=None, q=None, bg=None, s=3.0, lbe_w=1.0, phi_scale=1.0, soft_only=False):
    """logits (B, n_out) [8 lớp + (tuỳ chọn) nền]; y (B,) nhãn 0..n_out−1 (nền = bg). weight (B,) trọng số mẫu (vd. trọng số lớp).
    q (B,) ∈ [0, 1] nhãn mềm IoU kiểu v5 --bg: tgt = q · SORD(y) + (1 − q) · nền (cần bg). soft_only=True -> chỉ SoftCE (ablation SORD).
    Trả (loss, dict thành phần)."""
    B, n = logits.shape; z = logits.float(); dev = z.device
    T = sord_targets(n, phi_scale).to(dev)[y]
    if q is not None:
        assert bg is not None, "q cần chỉ số lớp nền"
        q = q.float().clamp(0, 1); T = T * q[:, None]; T[:, bg] += 1 - q
    soft = -(T * F.log_softmax(z, 1)).sum(1)
    rk = chain_rank(n).to(dev)[y]; on = rk >= 0
    if q is not None:
        on = on & (q > 0)
    reg = torch.zeros(B, device=dev)
    if not soft_only and on.any():
        zc = z[on][:, CHAIN]; d = zc[:, 1:] - zc[:, :-1]                      # d_k = z_{k+1} − z_k, k = 0..4
        k = torch.arange(len(CHAIN) - 1, device=dev)[None]; yr = rk[on][:, None]
        r = torch.where(k < yr, -d, d)                                         # Eq. (3)
        reg[on] = lbe(r, s).sum(1)
        if q is not None:
            reg[on] = reg[on] * q[on]                                          # mẫu "nửa nền" chịu ràng buộc thứ bậc nhẹ hơn
    w = torch.ones(B, device=dev) if weight is None else weight.float()
    tot = soft + lbe_w * reg
    loss = (w * tot).sum() / w.sum()
    with torch.no_grad():
        parts = dict(soft=float((w * soft).sum() / w.sum()), lbe=float((w * reg).sum() / w.sum()))
    return loss, parts


# Tỉ lệ dự đoán chỉ có một đỉnh.
def unimodal_rate(prob, y):
    """Tỉ lệ mẫu có nhãn trên thang mà phân bố xác suất trên 6 lớp thang là MỘT ĐỈNH (tăng tới argmax rồi giảm)."""
    n = prob.shape[1]; rk = chain_rank(n).to(prob.device)[y]; on = rk >= 0
    if not on.any():
        return float("nan")
    p = prob[on][:, CHAIN]; m = p.argmax(1, keepdim=True); d = p[:, 1:] - p[:, :-1]
    k = torch.arange(len(CHAIN) - 1, device=p.device)[None]
    ok = torch.where(k < m, d >= 0, d <= 0).all(1)
    return float(ok.float().mean())


if __name__ == "__main__":                                                  # test: liên tục của Î, gradient khớp Bảng I của bài, mục tiêu SORD
    torch.manual_seed(0); s = 3.0
    t = torch.tensor([-1 / s ** 2 - 1e-6, -1 / s ** 2 + 1e-6]); v = lbe(t, s); assert abs(v[0] - v[1]) < 1e-4, v
    r = torch.tensor([-2.0, -0.05], requires_grad=True); lbe(r, s).sum().backward()
    assert torch.allclose(r.grad, torch.tensor([-1 / (s * -2.0), s])), r.grad              # Î'(r) = −1/(s r) trong, = s ngoài
    T = sord_targets(9); assert torch.allclose(T.sum(1), torch.ones(9))
    for i, c in enumerate(CHAIN):
        assert T[c][CHAIN].argmax() == i
    assert T[CLASSES.index("ENDO")][CLASSES.index("ENDO")] == 1 and T[8][8] == 1
    z = torch.randn(64, 9, requires_grad=True); y = torch.randint(0, 9, (64,)); q = torch.rand(64)
    for kw in (dict(), dict(q=q, bg=8), dict(soft_only=True)):
        L, parts = orcu_loss(z, y, **kw); L.backward(); assert torch.isfinite(L) and torch.isfinite(z.grad).all(); z.grad = None
    # một đỉnh đúng -> LBE nhỏ; sai chiều -> LBE lớn
    good = torch.zeros(1, 9); good[0, CHAIN] = torch.tensor([0., 1, 3, 1, 0, -1]); bad = good.clone(); bad[0, CHAIN] = torch.tensor([3., 0, 1, 0, 2, -1])
    yl = torch.tensor([CHAIN[2]]); assert orcu_loss(good, yl)[1]["lbe"] < orcu_loss(bad, yl)[1]["lbe"]
    assert unimodal_rate(torch.softmax(good, 1), yl) == 1.0 and unimodal_rate(torch.softmax(bad, 1), yl) == 0.0
    print("orcu_loss: mọi test OK | CHAIN", CHAIN_NAMES, "| SORD hàng LSIL:", [round(float(x), 3) for x in T[CHAIN[2]][CHAIN]])
