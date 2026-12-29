"""BLOCK 7 — GIAI ĐOẠN 1: encoder tế bào = cross-attention (Q = token nhân, K,V = token ngữ cảnh) + MLP phụ.
Huấn luyện 5-fold theo SLIDE (cột fold của nodes.csv), sampler cân bằng theo nhãn (mỗi batch số mẫu mỗi nhãn bằng nhau), focal loss.
Mỗi fold tạo xác suất OUT-OF-FOLD cho ảnh bị giữ lại -> dùng làm node feature ở giai đoạn 2 (không rò rỉ nhãn).

Chạy:  python src/s07_stage1_encoder.py --epochs 8
       python src/s07_stage1_encoder.py --tokens stage1_limit --epochs 2 --n_batches 20 --folds 0 1   (thử nhỏ)
Kết quả: preprocessed_data/pipeline_ver1/stage1/{fold{f}.pt, oof_probs.csv}
         outputs/pipeline_ver1/s07_stage1/{oof_confusion.png, oof_report.csv}
"""
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, confusion_matrix, recall_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import WORK, OUT, GRID, EMB_DIM, NUM_CLASSES, ID2CLASS, SEED, N_FOLDS

T = GRID * GRID


class CellEncoder(nn.Module):
    """Token nhân (Q) hỏi token ngữ cảnh (K, V) -> embedding z mỗi tế bào; MLP phụ chỉ để huấn luyện giai đoạn 1."""
    def __init__(self, in_dim=EMB_DIM, d=256, heads=8, n_cls=NUM_CLASSES):
        super().__init__()
        self.pn = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d))
        self.pw = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d))
        self.pos_n = nn.Parameter(torch.zeros(1, T, d)); self.pos_w = nn.Parameter(torch.zeros(1, T, d))
        self.attn = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(0.3), nn.Linear(d, n_cls))

    def forward(self, tn, tw, nvalid, wvalid):
        q = self.pn(tn) + self.pos_n
        kv = self.pw(tw) + self.pos_w
        o, _ = self.attn(q, kv, kv, key_padding_mask=~wvalid)           # token ngữ cảnh phần pad bị bỏ qua
        h = self.norm(q + o)
        m = nvalid.float().unsqueeze(-1)
        z = (h * m).sum(1) / m.sum(1).clamp(min=1)                       # pool trên token nhân hợp lệ
        return z, self.head(z)


def focal_loss(logits, y, gamma=2.0):
    logp = F.log_softmax(logits, -1).gather(1, y[:, None])[:, 0]
    return (-(1 - logp.exp()) ** gamma * logp).mean()


class BalancedBatchSampler:
    """Mỗi batch lấy n_per_class mẫu mỗi nhãn (lấy lặp lại nếu nhãn hiếm hơn)."""
    def __init__(self, labels, n_per_class, n_batches, seed=0):
        labels = np.asarray(labels)
        self.by_class = [np.where(labels == c)[0] for c in np.unique(labels)]
        self.n, self.n_batches, self.rng = n_per_class, n_batches, np.random.default_rng(seed)

    def __iter__(self):
        for _ in range(self.n_batches):
            b = np.concatenate([self.rng.choice(i, self.n, replace=len(i) < self.n) for i in self.by_class])
            self.rng.shuffle(b)
            yield b


class TokenStore:
    """Đọc token từ file .npy memmap theo chỉ số hàng."""
    def __init__(self, d):
        self.nt = np.load(d / "narrow_tok.npy", mmap_mode="r"); self.wt = np.load(d / "wide_tok.npy", mmap_mode="r")
        self.nv = np.load(d / "narrow_valid.npy"); self.wv = np.load(d / "wide_valid.npy")
        self.index = pd.read_csv(d / "index.csv")

    def batch(self, rows, device):
        rows = np.sort(np.asarray(rows))
        f = lambda a: torch.from_numpy(np.asarray(a[rows], dtype=np.float32)).to(device)
        return rows, f(self.nt), f(self.wt), torch.from_numpy(self.nv[rows]).to(device), torch.from_numpy(self.wv[rows]).to(device)


@torch.no_grad()
def predict_probs(model, store, rows, device, bs=256):
    model.eval(); out = []
    for i in range(0, len(rows), bs):
        _, tn, tw, nv, wv = store.batch(rows[i:i + bs], device)
        out.append(F.softmax(model(tn, tw, nv, wv)[1], -1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, NUM_CLASSES))


def report(y, p, title, save_dir=None):
    pred = p.argmax(1)
    f1 = f1_score(y, pred, average="macro"); acc = (pred == y).mean()
    rec = recall_score(y, pred, average=None, labels=range(NUM_CLASSES), zero_division=0)
    print(f"[{title}] macro-F1 {f1:.3f} | acc {acc:.3f} | recall: " + ", ".join(f"{ID2CLASS[c]} {rec[c]:.2f}" for c in range(NUM_CLASSES)))
    if save_dir is not None:
        cm = confusion_matrix(y, pred, labels=range(NUM_CLASSES), normalize="true")
        plt.figure(figsize=(6, 5)); plt.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        names = [ID2CLASS[c] for c in range(NUM_CLASSES)]
        plt.xticks(range(NUM_CLASSES), names, rotation=45); plt.yticks(range(NUM_CLASSES), names)
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES): plt.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7)
        plt.title(f"{title}  (hàng = nhãn thật)"); plt.tight_layout(); plt.savefig(save_dir / "oof_confusion.png", dpi=90); plt.close()
        pd.DataFrame({"label": names, "recall": rec}).assign(macro_f1=f1).to_csv(save_dir / "oof_report.csv", index=False)
    return f1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="stage1_tokens")
    ap.add_argument("--name", default="stage1", help="thư mục lưu mô hình + oof trong preprocessed_data/pipeline_ver1")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--n_batches", type=int, default=200, help="số batch mỗi epoch")
    ap.add_argument("--n_per_class", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    a = ap.parse_args()
    dev = "cuda"
    store = TokenStore(WORK / a.tokens); idx = store.index
    sdir = WORK / a.name; sdir.mkdir(exist_ok=True)
    odir = OUT / ("s07_" + a.name); odir.mkdir(parents=True, exist_ok=True)

    oof = []
    for f in a.folds:
        torch.manual_seed(SEED + f)
        tr = idx[(idx.split == "train") & (idx.fold != f)]                  # train: mọi biến thể
        va = idx[(idx.fold == f) & (idx.variant == 0)]                       # ảnh giữ lại: chỉ biến thể 0
        model = CellEncoder().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
        total = a.epochs * a.n_batches; sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total)
        sampler = BalancedBatchSampler(tr.label.to_numpy(), a.n_per_class, a.n_batches, seed=SEED + f)
        for ep in range(a.epochs):
            model.train(); losses = []
            sampler.n_batches = a.n_batches
            for b in sampler:
                rows = tr.row.to_numpy()[b]
                rows_sorted, tn, tw, nv, wv = store.batch(rows, dev)
                y = torch.from_numpy(idx.label.to_numpy()[rows_sorted]).to(dev)
                loss = focal_loss(model(tn, tw, nv, wv)[1], y)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step(); losses.append(loss.item())
            print(f"fold {f} epoch {ep + 1}/{a.epochs} loss {np.mean(losses):.4f}")
        torch.save(model.state_dict(), sdir / f"fold{f}.pt")
        p = predict_probs(model, store, va.row.to_numpy(), dev)
        d = va[["node_id", "fold", "label"]].reset_index(drop=True)
        oof.append(pd.concat([d, pd.DataFrame(p, columns=[f"p{c}" for c in range(NUM_CLASSES)])], axis=1))
        if len(va): report(va.label.to_numpy(), p, f"fold {f} OOF")
    oof = pd.concat(oof, ignore_index=True)
    oof.to_csv(sdir / "oof_probs.csv", index=False)
    if len(oof):
        report(oof.label.to_numpy(), oof[[f"p{c}" for c in range(NUM_CLASSES)]].to_numpy(), "OOF toàn bộ", odir)

    # hold-out (val chính thức): trung bình các mô hình fold đã train
    ho = idx[(idx.split == "val") & (idx.variant == 0)]
    if len(ho):
        ps = []
        for f in a.folds:
            m = CellEncoder().to(dev); m.load_state_dict(torch.load(sdir / f"fold{f}.pt")); ps.append(predict_probs(m, store, ho.row.to_numpy(), dev))
        report(ho.label.to_numpy(), np.mean(ps, 0), "hold-out (val chính thức, trung bình các fold)")
