"""BLOCK 20 — FINE-TUNE backbone (mặc định UNI2-h) cho phân loại tế bào 9 lớp (8 nhãn Bethesda + 'không nhãn'), rồi chấm trên hold-out.
- Hai crop (hẹp 100 và rộng 300, resize 224) đi qua CÙNG backbone; đặc trưng = [cls, trung bình patch] của mỗi crop, nối lại -> LayerNorm -> Dropout -> Linear(9).
- Chỉ mở khoá N khối transformer cuối + LayerNorm cuối + đầu phân loại (--n_unfreeze); các khối trước đóng băng và chạy dưới no_grad. Không cần thư viện LoRA.
- Mỗi batch lấy số mẫu mỗi lớp bằng nhau (sampler cân bằng 9 lớp), cross-entropy có label smoothing.
- Augmentation (trên GPU): lật/xoay 8 biến thể dùng chung cho 2 crop, phóng to/thu nhỏ ±10%, dịch nhẹ, đổi độ sáng/tương phản/bão hoà/kênh màu nhẹ.
- Chọn mô hình theo macro-F1 trên fold kiểm tra (--val_fold, mặc định 0, fold này KHÔNG dùng để huấn luyện). Hold-out (--holdout_fold, mặc định -1 = val chính thức) chỉ dùng chấm cuối.
- Đầu ra cho hold-out: bảng precision/recall/F1 từng nhãn, accuracy, và file dự đoán (cùng định dạng s11 + cột p_lab = 1 - P(không nhãn)) để chấm mAP chính thức.
  conf của nhãn k = det_score x softmax9_k = det_score x softmax8_k x p_lab  (dùng --lab_pow 1 khi chấm).

Chạy:  python -u src/s19_make_finetune_data.py
       python -u src/s20_finetune.py --backbone uni2-h --epochs 8
Thử nhỏ (máy local 4 GB): python -u src/s20_finetune.py --backbone uni --data ft_data_limit --nodes_csv nodes_limit.csv --holdout_fold 3 --epochs 1 --steps 6 --batch 9 --gt all
Kết quả: <RIVA_WORK>/finetune/<tag>.pt (phần được huấn luyện), <RIVA_OUT>/s20_finetune/<tag>_{log.csv, holdout_pred.csv, per_class.csv}
"""
import argparse
import math
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support, f1_score, roc_auc_score

from config import WORK, OUT, NUM_CLASSES, ID2CLASS, SEED, CROP_SMALL, CROP_LARGE, load_image
from s01_preprocess import stainnet_normalize
from s04_crops import crop_pad
from s16_feature_probe import BACKBONES

import timm  # noqa: F401
BG = NUM_CLASSES                      # id lớp 'không nhãn'
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_fp32(name, dev):
    spec = BACKBONES[name]
    with torch.device(dev):
        m = timm.create_model(pretrained=False, **spec["kw"])
    m.load_state_dict(torch.load(spec["dir"] / "pytorch_model.bin", map_location="cpu", weights_only=True), strict=True)
    return m


class FineTuneNet(nn.Module):
    def __init__(self, backbone, n_unfreeze, n_cls=NUM_CLASSES + 1, drop=0.3):
        super().__init__()
        self.m, self.n_unf = backbone, n_unfreeze
        for p in self.m.parameters():
            p.requires_grad = False
        for blk in self.m.blocks[-n_unfreeze:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.m.norm.parameters():
            p.requires_grad = True
        d = self.m.embed_dim
        self.head = nn.Sequential(nn.LayerNorm(4 * d), nn.Dropout(drop), nn.Linear(4 * d, n_cls))

    def feats(self, x):
        m = self.m
        x = m.patch_embed(x); x = m._pos_embed(x); x = m.patch_drop(x); x = m.norm_pre(x)
        with torch.no_grad():
            for blk in m.blocks[:-self.n_unf]:
                x = blk(x)
        for blk in m.blocks[-self.n_unf:]:
            x = blk(x)
        x = m.norm(x)
        return torch.cat([x[:, 0], x[:, m.num_prefix_tokens:].mean(1)], 1)

    def forward(self, xn, xw):
        B = len(xn)
        f = self.feats(torch.cat([xn, xw]))
        return self.head(torch.cat([f[:B], f[B:]], 1))

    def trainable_state(self):
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if any(k.startswith(p) for p in (f"m.blocks.{len(self.m.blocks) - self.n_unf + i}." for i in range(self.n_unf))) or k.startswith("m.norm.") or k.startswith("head.")}


# ---------------- tiền xử lý và augmentation trên GPU ----------------
def to_tensor(batch_u8, dev):
    x = torch.from_numpy(np.ascontiguousarray(batch_u8)).to(dev).permute(0, 3, 1, 2).float() / 255
    return F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)


def norm(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def augment(xn, xw):
    B, dev = len(xn), xn.device
    k = torch.randint(0, 8, (B,), device=dev)
    for kk in range(8):                                                  # lật/xoay dùng chung cho 2 crop
        idx = (k == kk).nonzero(as_tuple=True)[0]
        if len(idx):
            for t in (xn, xw):
                y = torch.rot90(t[idx], kk % 4, dims=(2, 3))
                t[idx] = y.flip(3) if kk >= 4 else y
    s = torch.empty(B, device=dev).uniform_(0.9, 1.1)                    # phóng to/thu nhỏ ±10%
    out = []
    for t, shift in ((xn, 0.12), (xw, 0.04)):
        tx, ty = (torch.empty(B, device=dev).uniform_(-shift, shift) for _ in range(2))
        theta = torch.zeros(B, 2, 3, device=dev); theta[:, 0, 0] = 1 / s; theta[:, 1, 1] = 1 / s; theta[:, 0, 2] = tx; theta[:, 1, 2] = ty
        out.append(F.grid_sample(t, F.affine_grid(theta, t.shape, align_corners=False), mode="bilinear", padding_mode="border", align_corners=False))
    b = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.85, 1.15)         # màu: dùng chung cho 2 crop của cùng tế bào
    c = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.85, 1.15)
    sat = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.85, 1.15)
    g = torch.empty(B, 3, 1, 1, device=dev).uniform_(0.95, 1.05)
    res = []
    for t in out:
        t = t * b
        t = (t - t.mean((1, 2, 3), keepdim=True)) * c + t.mean((1, 2, 3), keepdim=True)
        gray = t.mean(1, keepdim=True); t = (t - gray) * sat + gray
        res.append((t * g).clamp(0, 1))
    return res


class BalancedSampler:
    def __init__(self, labels, batch, seed):
        self.by = [np.where(labels == c)[0] for c in range(NUM_CLASSES + 1) if (labels == c).any()]
        self.batch, self.rng = batch, np.random.default_rng(seed)

    def next(self):
        per = max(1, self.batch // len(self.by))
        idx = np.concatenate([self.rng.choice(g, per, replace=len(g) < per) for g in self.by])
        extra = self.batch - len(idx)
        if extra > 0:
            idx = np.concatenate([idx, self.rng.choice(np.concatenate(self.by), extra)])
        self.rng.shuffle(idx)
        return np.sort(idx)


@torch.no_grad()
def predict_arrays(net, nar, wid, dev, bs=64):
    net.eval(); out = []
    for i in range(0, len(nar), bs):
        xn = norm(to_tensor(nar[i:i + bs], dev)); xw = norm(to_tensor(wid[i:i + bs], dev))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(net(xn, xw).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, NUM_CLASSES + 1))


def report(y, logits, title, show=True):
    """y: nhãn 0..7 (chỉ tế bào có nhãn); logits (n, 9): dự đoán 8 lớp = argmax 8 logit đầu."""
    p = logits[:, :NUM_CLASSES].argmax(1)
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=range(NUM_CLASSES), zero_division=0)
    acc, mf1 = float((y == p).mean()), float(f1.mean())
    if show:
        print(f"[{title}] accuracy {acc:.3f} | macro-F1 {mf1:.3f} | macro-precision {pr.mean():.3f} | macro-recall {rc.mean():.3f}")
        print("   " + " | ".join(f"{ID2CLASS[c]} P{pr[c]:.2f} R{rc[c]:.2f} F{f1[c]:.2f}" for c in range(NUM_CLASSES)))
    return acc, mf1, pd.DataFrame({"nhãn": [ID2CLASS[c] for c in range(NUM_CLASSES)], "precision": pr, "recall": rc, "f1": f1, "số_mẫu": sup})


def bg_auc(labels, logits):
    p_lab = 1 - torch.softmax(torch.from_numpy(logits), 1)[:, BG].numpy()
    t = (labels != BG).astype(int)
    return float(roc_auc_score(t, p_lab)) if 0 < t.sum() < len(t) else float("nan")


def predict_holdout(net, nodes, dev, bs=64):
    """Dự đoán mọi detection của ảnh hold-out (StainNet -> crop -> mô hình). Trả DataFrame cùng định dạng s11 + p_lab."""
    rows = []
    for f, g in nodes.groupby("image_filename", sort=True):
        img = stainnet_normalize(load_image(f))
        nar = np.stack([crop_pad(img, x, y, CROP_SMALL)[0] for x, y in zip(g.x, g.y)])
        wid = np.stack([crop_pad(img, x, y, CROP_LARGE)[0] for x, y in zip(g.x, g.y)])
        lg = predict_arrays(net, nar, wid, dev, bs)
        p9 = torch.softmax(torch.from_numpy(lg), 1).numpy()
        d = pd.DataFrame({"image_filename": f, "x": g.x.to_numpy(), "y": g.y.to_numpy(), "det_score": g.det_score.to_numpy(),
                          "y_label": g.y_label.to_numpy(), "gt_added": 0, "p_lab": 1 - p9[:, BG]})
        for c in range(NUM_CLASSES):
            d[f"l{c}"] = lg[:, c]
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="uni2-h", choices=list(BACKBONES))
    ap.add_argument("--data", default="ft_data")
    ap.add_argument("--nodes_csv", default="nodes.csv")
    ap.add_argument("--val_fold", type=int, default=0)
    ap.add_argument("--holdout_fold", type=int, default=-1)
    ap.add_argument("--n_unfreeze", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300, help="số bước mỗi epoch")
    ap.add_argument("--batch", type=int, default=36, help="số tế bào mỗi batch (mỗi tế bào 2 crop)")
    ap.add_argument("--lr_backbone", type=float, default=2e-5)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--smooth", type=float, default=0.1)
    ap.add_argument("--gt", default="val")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(SEED); np.random.seed(SEED)
    tag = a.tag or f"{a.backbone}_u{a.n_unfreeze}"
    d = WORK / a.data
    nar = np.load(d / "narrow.npy", mmap_mode="r"); wid = np.load(d / "wide.npy", mmap_mode="r"); meta = pd.read_csv(d / "meta.csv")
    y = meta.label.to_numpy(); fold = meta.fold.to_numpy()
    tr = np.where(fold != a.val_fold)[0]; va = np.where(fold == a.val_fold)[0]
    print(f"huấn luyện {len(tr)} mẫu, kiểm tra (fold {a.val_fold}) {len(va)} mẫu | mẫu huấn luyện mỗi lớp (8 = không nhãn): {np.bincount(y[tr], minlength=NUM_CLASSES + 1).tolist()}")

    t0 = time.time(); net = FineTuneNet(load_fp32(a.backbone, dev), a.n_unfreeze).to(dev)
    n_tr = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"nạp {a.backbone} ({time.time() - t0:.0f}s) | tham số huấn luyện {n_tr / 1e6:.0f}M / tổng {sum(p.numel() for p in net.parameters()) / 1e6:.0f}M")
    bb = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith("m.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": a.lr_backbone}, {"params": net.head.parameters(), "lr": a.lr_head}], weight_decay=0.05)
    total = a.epochs * a.steps; warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    sampler = BalancedSampler(y[tr], a.batch, SEED)
    odir = OUT / "s20_finetune"; odir.mkdir(parents=True, exist_ok=True); (WORK / "finetune").mkdir(exist_ok=True)
    best, log, step = -1.0, [], 0
    for ep in range(a.epochs):
        net.train(); net.m.eval(); losses = []; t0 = time.time()            # phần đóng băng luôn ở chế độ eval
        for blk in net.m.blocks[-a.n_unfreeze:]:
            blk.train()
        for _ in range(a.steps):
            idx = tr[sampler.next()]
            xn, xw = augment(to_tensor(nar[idx], dev), to_tensor(wid[idx], dev))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(norm(xn), norm(xw))
            loss = F.cross_entropy(logits.float(), torch.from_numpy(y[idx]).to(dev), label_smoothing=a.smooth)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            losses.append(loss.item()); step += 1
        lg = predict_arrays(net, nar[va], wid[va], dev)
        m = y[va] < NUM_CLASSES
        acc, mf1, _ = report(y[va][m], lg[m], f"epoch {ep + 1}/{a.epochs} | loss {np.mean(losses):.3f} | {time.time() - t0:.0f}s | fold {a.val_fold}", show=False)
        auc = bg_auc(y[va], lg) if (y[va] == BG).any() else float("nan")
        print(f"epoch {ep + 1}/{a.epochs} | loss {np.mean(losses):.3f} | kiểm tra: accuracy {acc:.3f} macro-F1 {mf1:.3f} AUC(có nhãn/không nhãn) {auc:.3f} | {time.time() - t0:.0f}s", flush=True)
        log.append(dict(epoch=ep + 1, loss=float(np.mean(losses)), val_acc=acc, val_macro_f1=mf1, val_auc_lab=auc))
        if mf1 > best:
            best = mf1; torch.save(net.trainable_state(), WORK / "finetune" / f"{tag}.pt")
    pd.DataFrame(log).to_csv(odir / f"{tag}_log.csv", index=False)
    print(f"\nMô hình tốt nhất (macro-F1 kiểm tra {best:.3f}) lưu ở {WORK / 'finetune' / (tag + '.pt')}")

    # ---- hold-out ----
    sd = torch.load(WORK / "finetune" / f"{tag}.pt"); net.load_state_dict(sd, strict=False)
    nodes = pd.read_csv(WORK / a.nodes_csv); nodes = nodes[(nodes.fold == a.holdout_fold) & (nodes.source == "det")]
    if nodes.empty:
        print("Không có node hold-out (fold =", a.holdout_fold, ") trong", a.nodes_csv); raise SystemExit
    t0 = time.time(); ho = predict_holdout(net, nodes, dev)
    ho.to_csv(odir / f"{tag}_holdout_pred.csv", index=False)
    print(f"\nDự đoán hold-out: {len(ho)} detection, {ho.image_filename.nunique()} ảnh ({time.time() - t0:.0f}s) -> {odir / (tag + '_holdout_pred.csv')}")
    lab = ho[ho.y_label >= 0]
    acc, mf1, tab = report(lab.y_label.to_numpy(), lab[[f"l{c}" for c in range(NUM_CLASSES)]].to_numpy(), f"HOLD-OUT trên {len(lab)} tế bào có nhãn đã được detector tìm thấy")
    tab.to_csv(odir / f"{tag}_per_class.csv", index=False); print(tab.round(3).to_string(index=False))

    # ---- mAP chính thức ----
    from s12_postprocess import logits_to_predictions, to_submission
    from s17_challenge_metric import official, load_gt, restrict_gt, dedup_by_distance
    gts = restrict_gt(load_gt(a.gt), ho, strict=False)
    dd = dedup_by_distance(ho, 15)
    print("\nmAP CHÍNH THỨC trên hold-out (topk=8, dedup=15, thr=0.001):")
    for lp, cp in ((0, 1), (0, 0.25), (1, 1), (1, 0.5), (1, 0.25)):
        r = official(to_submission(logits_to_predictions(dd, 1.0, 0.001, 8, 1.0, cp, extra_col="p_lab", extra_pow=lp)), gts)
        print(f"  lab_pow={lp} cls_pow={cp} -> mAP {r['map']:.4f} | mAP50 {r['map_50']:.4f} | mAP75 {r['map_75']:.4f}")
    print("  (lab_pow=1 dùng conf = det_score x softmax9: đã gồm xác suất 'không nhãn')")
