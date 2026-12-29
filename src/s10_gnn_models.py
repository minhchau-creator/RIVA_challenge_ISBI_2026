"""BLOCK 10 — 5 biến thể GNN (viết thuần PyTorch, đồ thị kNN bậc cố định k):
  none      : không GNN (baseline: chỉ MLP trên node feature)
  gcn       : trung bình hàng xóm (gồm chính nó)
  sage      : GraphSAGE  [self || mean hàng xóm]
  gatv2     : GATv2, attention có dùng đặc trưng cạnh
  edgeconv  : EdgeConv  [h_i || h_j - h_i] rồi MLP, gộp bằng max
Mọi mô hình: input (N, F) -> Linear -> L lớp residual -> MLP -> logits (N, 8).

Chạy thử (kiểm tra shape + đếm tham số + backward):  python src/s10_gnn_models.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import EMB_DIM, NUM_CLASSES

NODE_DIM = EMB_DIM + NUM_CLASSES        # embedding backbone || xác suất OOF giai đoạn 1
E_DIM = 3                               # [dist, dx, dy]


def add_self_loop(nbr, nmask, ef):
    """Thêm chính nó làm 'hàng xóm' đầu tiên để mỗi node luôn có ít nhất 1 hàng xóm hợp lệ."""
    N = nbr.shape[0]
    self_idx = torch.arange(N, device=nbr.device)[:, None]
    return (torch.cat([self_idx, nbr], 1), torch.cat([torch.ones(N, 1, dtype=torch.bool, device=nbr.device), nmask], 1),
            torch.cat([torch.zeros(N, 1, ef.shape[-1], device=ef.device), ef], 1))


class GCNLayer(nn.Module):
    def __init__(self, d):
        super().__init__(); self.lin = nn.Linear(d, d)

    def forward(self, h, nbr, nmask, ef):
        nbr, nmask, _ = add_self_loop(nbr, nmask, ef)
        m = nmask.float().unsqueeze(-1)
        return F.relu(self.lin((h[nbr] * m).sum(1) / m.sum(1)))


class SAGELayer(nn.Module):
    def __init__(self, d):
        super().__init__(); self.lin = nn.Linear(2 * d, d)

    def forward(self, h, nbr, nmask, ef):
        m = nmask.float().unsqueeze(-1)
        mean = (h[nbr] * m).sum(1) / m.sum(1).clamp(min=1)
        return F.relu(self.lin(torch.cat([h, mean], -1)))


class GATv2Layer(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.H, self.dh = heads, d // heads
        self.ws, self.wt, self.wv = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.we = nn.Linear(E_DIM, d)
        self.a = nn.Parameter(torch.randn(heads, self.dh) * 0.1)

    def forward(self, h, nbr, nmask, ef):
        nbr, nmask, ef = add_self_loop(nbr, nmask, ef)
        N, K = nbr.shape
        s = self.ws(h).view(N, 1, self.H, self.dh)
        t = self.wt(h)[nbr].view(N, K, self.H, self.dh)
        e = self.we(ef).view(N, K, self.H, self.dh)
        score = (F.leaky_relu(s + t + e, 0.2) * self.a).sum(-1)                  # (N, K, H)
        score = score.masked_fill(~nmask[..., None], float("-inf"))
        alpha = torch.softmax(score, dim=1)
        v = self.wv(h)[nbr].view(N, K, self.H, self.dh)
        return F.relu((alpha.unsqueeze(-1) * v).sum(1).reshape(N, -1))


class EdgeConvLayer(nn.Module):
    def __init__(self, d):
        super().__init__(); self.mlp = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, d))

    def forward(self, h, nbr, nmask, ef):
        nbr, nmask, _ = add_self_loop(nbr, nmask, ef)
        hi = h[:, None].expand(-1, nbr.shape[1], -1)
        m = self.mlp(torch.cat([hi, h[nbr] - hi], -1))                           # (N, K, d)
        return F.relu(m.masked_fill(~nmask[..., None], float("-inf")).max(1).values)


LAYERS = {"gcn": GCNLayer, "sage": SAGELayer, "gatv2": GATv2Layer, "edgeconv": EdgeConvLayer}


class GNNNet(nn.Module):
    def __init__(self, kind="gatv2", in_dim=NODE_DIM, hid=256, n_layers=2, n_cls=NUM_CLASSES, drop=0.2):
        super().__init__()
        self.kind = kind
        self.proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hid), nn.ReLU(), nn.Dropout(drop))
        self.layers = nn.ModuleList([LAYERS[kind](hid) for _ in range(n_layers)] if kind != "none" else [])
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in self.layers])
        self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, n_cls))

    def forward(self, x, nbr, nmask, ef):
        h = self.proj(x)
        for layer, norm in zip(self.layers, self.norms):
            h = norm(h + self.drop(layer(h, nbr, nmask, ef)))
        return self.head(h)


if __name__ == "__main__":
    from s09_graph import build_knn
    N = 120
    xy = torch.rand(N, 2).numpy() * 1024
    nbr, nmask, ef = build_knn(xy, 8)
    x = torch.randn(N, NODE_DIM)
    for kind in ["none", "gcn", "sage", "gatv2", "edgeconv"]:
        net = GNNNet(kind)
        out = net(x, nbr, nmask, ef)
        out.sum().backward()
        ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        print(f"{kind:9s} out {tuple(out.shape)} | tham số {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M | grad hợp lệ: {ok}")
    # ảnh rất ít node (N <= k): không được NaN
    nbr, nmask, ef = build_knn(xy[:3], 8)
    for kind in ["gcn", "sage", "gatv2", "edgeconv"]:
        out = GNNNet(kind)(x[:3], nbr, nmask, ef)
        assert torch.isfinite(out).all(), kind
    nbr, nmask, ef = build_knn(xy[:1], 8)
    for kind in ["gcn", "sage", "gatv2", "edgeconv"]:
        assert torch.isfinite(GNNNet(kind)(x[:1], nbr, nmask, ef)).all(), kind
    print("Ảnh có 1 hoặc 3 node: không có NaN.")
