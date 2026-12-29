"""TẦNG 4 · biến thể B (gộp đồ thị) và C (Graph Transformer), học PHẦN SỬA trên logit tầng 3:
   logit cuối = logit tầng 3 + c · tanh(Δ),  lớp ra Δ khởi tạo bằng 0 -> lúc bắt đầu đúng bằng tầng 3.
B: Δ = MLP([h_i ‖ trung bình h của cả ảnh (trọng số det_score)]).
C: 2 lớp attention trên MỌI nút + nút [ẢNH] (token học được); bias khoảng cách -softplus(a_h)·d_ij/100 cho từng head
   (ưu tiên nhẹ nút gần); nút [ẢNH] không có bias.
Chống gán theo số đông: tế bào có nhãn khác số đông của ảnh x3 trọng số loss; 30 % số bước tắt ngữ cảnh
(B: vector ngữ cảnh = 0; C: mỗi nút chỉ nhìn chính nó); mức sửa giới hạn bởi c · tanh.
Train: mỗi bước 1 ảnh (= 1 đồ thị), cộng dồn gradient --accum ảnh; sampler theo ảnh ưu tiên ảnh có lớp hiếm;
loss = focal + thứ bậc trên nút có nhãn; chỉ giữ ngẫu nhiên 25 % nút NILM; nút y = -1 không tính loss.
Biến thể lật/xoay (nếu t33 lưu): chọn ngẫu nhiên khi train (toạ độ biến đổi theo), trung bình khi suy luận (TTA).
Suy luận: cộng log 4 vào logit NILM. Chọn epoch theo macro-F1 trên val.

Chạy:  python -u src/t42_graph.py --model C --epochs 30 [--seed 0]
       python -u src/t42_graph.py --model B --epochs 30
Kết quả: <RIVA3_WORK>/stage4/{model_<tên>.pt, pred_<tên>.csv}, tên = <B|C>_s<seed>
"""
import argparse
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import S, NILM_ID, NILM_KEEP, SEED
from geom import dihedral_xy
from graph_data import load_graphs, node_input, minority_mask, nilm_bias, write_preds, report, PRED_DIR, N_CLS
from t31_fusion import focal_ordinal_loss, class_weights


class ResidualHead(nn.Module):
    """Δ (8 lớp + 1 thứ bậc), khởi tạo bằng 0."""

    def __init__(self, d):
        super().__init__()
        self.fc = nn.Linear(d, N_CLS + 1)
        nn.init.zeros_(self.fc.weight); nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        return self.fc(x)


class GraphPool(nn.Module):                                         # B
    def __init__(self, f_in, d=256, drop=0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(f_in), nn.Linear(f_in, d), nn.GELU())
        self.mlp = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d), nn.GELU())
        self.out = ResidualHead(d)

    def forward(self, h, xy, w, no_ctx=False):
        x = self.inp(h)
        ctx = torch.zeros_like(x[:1]) if no_ctx else (x * w[:, None]).sum(0, keepdim=True) / w.sum().clamp(min=1e-6)
        return self.out(self.mlp(torch.cat([x, ctx.expand_as(x)], 1)))


class GTLayer(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)
        self.slope = nn.Parameter(torch.full((heads,), math.log(math.expm1(0.1))))   # softplus = 0.1 / 100 px lúc đầu

    def forward(self, x, dist, allow):
        n = len(x)
        q, k, v = self.qkv(self.ln1(x)).view(n, 3, self.h, self.dh).permute(1, 2, 0, 3)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dh) - F.softplus(self.slope)[:, None, None] * dist[None] / 100.0
        s = s.masked_fill(~allow[None], float("-inf"))
        a = self.drop(s.softmax(-1))
        x = x + self.o((a @ v).transpose(0, 1).reshape(n, -1))
        return x + self.ffn(self.ln2(x))


class GraphTransformer(nn.Module):                                  # C
    def __init__(self, f_in, d=256, heads=4, layers=2, drop=0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(f_in), nn.Linear(f_in, d))
        self.img = nn.Parameter(torch.randn(1, d) * 0.02)           # nút [ẢNH]
        self.layers = nn.ModuleList([GTLayer(d, heads, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out = ResidualHead(d)

    def forward(self, h, xy, w, no_ctx=False):
        n = len(h)
        x = torch.cat([self.img, self.inp(h)], 0)                   # chỉ số 0 = [ẢNH]
        dist = torch.zeros(n + 1, n + 1, device=h.device)
        dist[1:, 1:] = torch.cdist(xy, xy)
        if no_ctx:
            allow = torch.eye(n + 1, dtype=torch.bool, device=h.device)
        else:
            allow = torch.ones(n + 1, n + 1, dtype=torch.bool, device=h.device)
        for layer in self.layers:
            x = layer(x, dist, allow)
        return self.out(self.norm(x[1:]))


def apply_residual(g, v, delta, c):
    base_l = torch.as_tensor(g["logit"][:, v], device=delta.device); base_o = torch.as_tensor(g["ord"][:, v], device=delta.device)
    return base_l + c * torch.tanh(delta[:, :N_CLS]), base_o + c * torch.tanh(delta[:, N_CLS])


@torch.no_grad()
def predict(net, graphs, dev, c, use_cls=True, use_lora=True):
    net.eval(); Ls, Os = [], []
    for g in graphs:
        ps, os_ = [], []
        for v, k in enumerate(g["variants"]):
            h = torch.as_tensor(node_input(g, v, use_cls, use_lora), device=dev)
            xy = torch.as_tensor(dihedral_xy(g["xy"], int(k), S), dtype=torch.float32, device=dev)
            L, O = apply_residual(g, v, net(h, xy, torch.as_tensor(g["det"], device=dev)), c)
            ps.append(torch.softmax(L, 1).cpu().numpy()); os_.append(O.cpu().numpy())
        Ls.append(nilm_bias(np.log(np.mean(ps, 0) + 1e-8))); Os.append(np.mean(os_, 0))
    return Ls, Os


def main(a):
    rng = np.random.default_rng(SEED + a.seed); torch.manual_seed(SEED + a.seed)
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    tr = [g for g in load_graphs({"train"}) if (g["y"] >= 0).any()]
    val = load_graphs({"val"}); test = load_graphs({"test"})
    assert tr and val, "thiếu node_feats train / val (chạy t33)"
    y_all = np.concatenate([g["y"][g["y"] >= 0] for g in tr])
    freq = np.bincount(y_all, minlength=N_CLS) + 1
    img_w = np.array([np.sum(1.0 / np.sqrt(freq[np.unique(g["y"][g["y"] >= 0])])) for g in tr]); img_w /= img_w.sum()
    cw = class_weights(y_all, a.class_weight_pow).to(dev)
    use_cls, use_lora = not a.no_cls, not a.no_lora_feat
    f_in = node_input(tr[0], 0, use_cls, use_lora).shape[1]
    print(f"vector nút {f_in} chiều | CLS {use_cls} | xác suất LoRA {use_lora and tr[0].get('plora') is not None}")
    net = (GraphTransformer(f_in, a.d, a.heads, a.layers) if a.model == "C" else GraphPool(f_in, a.d)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.steps or len(tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(1, a.epochs * steps // a.accum + 1), pct_start=0.1)
    name = a.name or f"{a.model}_s{a.seed}"
    report(val, [g["logit"][:, 0] for g in val], "tầng 3 (không đồ thị), val")
    best, best_state = -1, None
    for ep in range(a.epochs):
        net.train(); tot = 0.0; opt.zero_grad(set_to_none=True)
        for it in range(steps):
            g = tr[rng.choice(len(tr), p=img_w)]
            v = int(rng.integers(len(g["variants"])))
            y = g["y"]; keep = y >= 0
            keep &= ~((y == NILM_ID) & (rng.random(len(y)) > NILM_KEEP))                 # chỉ giữ 25 % nút NILM
            if not keep.any():
                continue
            sw = np.where(minority_mask(y), a.minority_w, 1.0)[keep]
            h = torch.as_tensor(node_input(g, v, use_cls, use_lora), device=dev)
            xy = torch.as_tensor(dihedral_xy(g["xy"], int(g["variants"][v]), S), dtype=torch.float32, device=dev)
            delta = net(h, xy, torch.as_tensor(g["det"], device=dev), no_ctx=rng.random() < a.ctx_drop)
            L, O = apply_residual(g, v, delta, a.c)
            k = torch.as_tensor(np.flatnonzero(keep), device=dev)
            loss = focal_ordinal_loss(L[k], O[k], torch.as_tensor(y[keep], device=dev), cw, ord_w=a.ord_w,
                                      sample_w=torch.as_tensor(sw, dtype=torch.float32, device=dev))
            (loss / a.accum).backward(); tot += loss.item()
            if (it + 1) % a.accum == 0:
                nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        Lv, _ = predict(net, val, dev, a.c, use_cls, use_lora)
        s = report(val, Lv, f"{name} ep {ep + 1:2d} loss {tot / steps:.3f} | val")
        if s["macro_f1"] > best:
            best, best_state = s["macro_f1"], {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=best_state, args=vars(a), f_in=f_in, macro_f1=best), PRED_DIR / f"model_{name}.pt")
    allg = val + test
    L, O = predict(net, allg, dev, a.c, use_cls, use_lora)
    print(f"-> val macro-F1 tốt nhất {best:.4f}; {write_preds(allg, L, O, name)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["B", "C"], default="C"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--steps", type=int, default=0, help="0 = số ảnh train")
    ap.add_argument("--accum", type=int, default=4); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--d", type=int, default=256); ap.add_argument("--heads", type=int, default=4); ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--c", type=float, default=2.0, help="giới hạn mức sửa: c · tanh(Δ)")
    ap.add_argument("--ctx_drop", type=float, default=0.3); ap.add_argument("--minority_w", type=float, default=3.0)
    ap.add_argument("--ord_w", type=float, default=0.5); ap.add_argument("--class_weight_pow", type=float, default=0.0)
    ap.add_argument("--no_lora_feat", action="store_true", help="không đưa xác suất LoRA (t56) vào vector nút (vẫn ghi ra file để trộn ở tầng 5)")
    ap.add_argument("--no_cls", action="store_true", help="bỏ CLS UNI2-h khỏi vector nút (chỉ xác suất + hình thái + det) để giảm overfit")
    ap.add_argument("--name", default="", help="tên kết quả (mặc định <model>_s<seed>)")
    ap.add_argument("--device", default="cuda")
    main(ap.parse_args())
