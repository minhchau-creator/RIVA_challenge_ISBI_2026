"""TẦNG 1 · bước 6 — Huấn luyện bộ HIỆU CHỈNH TÂM ("box hiện tại -> box cuối cùng"), toạ độ HÌNH HỌC.
Mô hình: U-Net (encoder ResNet-34) nhận crop 128 x 128 lấy đúng tại tâm hiện tại (grid_sample, dưới pixel), 5 kênh:
  RGB ảnh gốc (không chuẩn hoá màu) | mask nhân CellposeSAM (nhị phân) | prior Gaussian ở giữa crop
-> heatmap 128 x 128 -> soft-argmax -> độ lệch (dx, dy) dưới pixel; tâm mới = tâm hiện tại + (dx, dy).
Dữ liệu train: tâm GT (đã đổi sang toạ độ hình học) cộng một độ lệch ngẫu nhiên, trộn 3 nguồn (--mix):
  det : lỗi thật của detector (vector det - GT của các cặp khớp <= 15 px trong --cells, ví dụ fused.csv; thiếu file thì Gauss σ = 4 px)
  nuc : điểm xuất phát từ tâm khối nhân (đúng như lúc suy luận khi tâm detector rơi vào mask hợp lệ)
  uni : đều trong ±25 px
Loss = L1(dx, dy) + (1 - IoU box 100 x 100). Augment: 8 biến thể lật/xoay (crop + vector đích), mask dropout 30 %, làm méo mask 20 %.
Chọn checkpoint theo IoU trung bình trên val (cùng cách sinh độ lệch, seed cố định).

Chạy:  python -u src/stage1/rt-detr/t16_refiner.py --cells fused.csv --epochs 30
Thử nhỏ (CPU):  --limit_images 8 --epochs 1 --steps 3 --batch 8 --no_pretrained --device cpu
Kết quả: <RIVA3_WORK>/refiner/{best.pt, log.csv}
"""
# THƯ VIỆN
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from config import WORK, S, REFINE_CROP, MATCH_PX, NUC_START_PX, SEED, EVAL_BOX, load_annotations, load_image, load_mask, to_geom
from geom import extract_patches, dihedral_tensor, dihedral_vec, iou_fixed

# Nơi lưu mô hình và giá trị chuẩn hoá màu.
OUT_DIR = WORK / "refiner"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---------------- mô hình ----------------
# KHỐI 1. MÔ HÌNH: khối tích chập cơ bản.
def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))


# U-Net: nhìn vùng quanh tâm tạm thời, vẽ bản đồ xác suất 'tâm thật nằm đâu'.
class RefinerUNet(nn.Module):
    """U-Net encoder ResNet-34, vào (B, 5, 128, 128) -> heatmap logit (B, 1, 128, 128)."""

    def __init__(self, in_ch=5, pretrained=True, sigma_prior=12.0, size=REFINE_CROP):
        super().__init__()
        import torchvision
        w = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet34(weights=w)
        conv = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        with torch.no_grad():                                   # 3 kênh RGB giữ trọng số pretrained, kênh thêm = trung bình RGB
            conv.weight[:, :3] = r.conv1.weight
            conv.weight[:, 3:] = r.conv1.weight.mean(1, keepdim=True)
        self.stem = nn.Sequential(conv, r.bn1, r.relu)          # /2, 64
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4   # /4 64, /8 128, /16 256, /32 512
        self.d3 = _block(512 + 256, 256); self.d2 = _block(256 + 128, 128); self.d1 = _block(128 + 64, 64)
        self.d0 = _block(64 + 64, 64); self.full = nn.Sequential(nn.Conv2d(in_ch, 32, 3, padding=1), nn.ReLU(True))
        self.dfull = _block(64 + 32, 32); self.head = nn.Conv2d(32, 1, 1)
        yy, xx = torch.meshgrid(torch.arange(size) + 0.5, torch.arange(size) + 0.5, indexing="ij")
        self.register_buffer("prior", torch.exp(-((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / (2 * sigma_prior ** 2))[None, None])
        self.register_buffer("coord_x", (xx - size / 2).reshape(-1)); self.register_buffer("coord_y", (yy - size / 2).reshape(-1))

    # Ghép đặc trưng tầng sâu với tầng nông.
    @staticmethod
    def _up(x, skip):
        return torch.cat([F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip], 1)

    # Đầu vào 5 kênh: ảnh màu, mask nhân, chấm sáng đánh dấu giữa crop.
    def forward(self, rgb, mask):
        """rgb: (B, 3, H, W) trong [0, 1]; mask: (B, 1, H, W) trong [0, 1]."""
        x = torch.cat([(rgb - MEAN.to(rgb)) / STD.to(rgb), mask, self.prior.expand(len(rgb), -1, -1, -1)], 1)
        e0 = self.stem(x); e1 = self.l1(self.pool(e0)); e2 = self.l2(e1); e3 = self.l3(e2); e4 = self.l4(e3)
        d = self.d3(self._up(e4, e3)); d = self.d2(self._up(d, e2)); d = self.d1(self._up(d, e1)); d = self.d0(self._up(d, e0))
        d = self.dfull(self._up(d, self.full(x)))
        return self.head(d)

    # Đổi bản đồ xác suất thành độ lệch (dx, dy), kèm độ chắc chắn.
    def offset(self, logits):
        """soft-argmax: heatmap -> (dx, dy) so với tâm crop (px) và độ sắc của đỉnh = khối xác suất trong bán kính 3 px quanh (dx, dy)."""
        p = logits.flatten(1).float().softmax(1)
        dx = (p * self.coord_x).sum(1); dy = (p * self.coord_y).sum(1)
        near = ((self.coord_x[None] - dx[:, None]) ** 2 + (self.coord_y[None] - dy[:, None]) ** 2) <= 9
        return dx, dy, (p * near).sum(1)


# Cắt ảnh và mask quanh từng tâm.
def refiner_inputs(img, binmask, centers, device, size=REFINE_CROP):
    """img uint8 (H, W, 3), binmask (H, W) {0, 1} -> rgb (N, 3, s, s) [0, 1] (ngoài ảnh = trắng), mask (N, 1, s, s)."""
    both = np.concatenate([img.astype(np.float32) / 255.0, binmask[..., None].astype(np.float32)], 2)
    p, valid = extract_patches(both, centers, size, fill=0.0, device=device)
    rgb = p[:, :3] + (1 - valid)                             # pad trắng (hằng số) ngoài ảnh
    return rgb.clamp(0, 1), p[:, 3:4]


# ---------------- dữ liệu ----------------
# KHỐI 2. DỮ LIỆU: detector thật thường lệch bao nhiêu.
def match_errors(cells, ann):
    """Vector lỗi (det - GT) của các cặp khớp Hungarian <= MATCH_PX, toạ độ hình học (cells đã ở toạ độ hình học)."""
    errs = []
    by = dict(tuple(cells.groupby("image_filename")))
    for f, g in ann.groupby("image_filename"):
        if f not in by:
            continue
        P = to_geom(g[["x", "y"]].to_numpy()); D = by[f][["x", "y"]].to_numpy()
        d = np.linalg.norm(P[:, None] - D[None], axis=2)
        gi, di = linear_sum_assignment(np.where(d <= MATCH_PX, d, 1e6))
        ok = d[gi, di] <= MATCH_PX
        errs.append(D[di[ok]] - P[gi[ok]])
    return np.concatenate(errs) if errs else np.zeros((0, 2))


# Tâm khối nhân chứa mỗi nhãn, nếu đủ gần.
def nucleus_starts(f, P, nuc_img, m):
    """Với mỗi GT (toạ độ hình học), tâm khối nhân chứa nó nếu hợp lệ (cách <= NUC_START_PX), ngược lại NaN."""
    out = np.full_like(P, np.nan)
    if m is None or nuc_img is None:
        return out
    ids = m[np.clip(np.floor(P[:, 1]).astype(int), 0, S - 1), np.clip(np.floor(P[:, 0]).astype(int), 0, S - 1)]
    t = nuc_img.set_index("nuc_id")
    for k, i in enumerate(ids):
        if i > 0 and i in t.index and t.at[i, "valid"]:
            c = np.array([t.at[i, "cx"], t.at[i, "cy"]])
            if np.hypot(*(c - P[k])) <= NUC_START_PX:
                out[k] = c
    return out


# Nạp sẵn ảnh, mask, nhãn vào RAM để train nhanh.
class Pool:
    """Giữ ảnh + mask nhị phân + GT (toạ độ hình học) + điểm xuất phát từ nhân của một tập ảnh trong RAM."""

    def __init__(self, ann, nuc, area_rng):
        self.imgs, self.masks, self.P, self.nucstart, self.img_idx = [], [], [], [], []
        nuc = nuc.assign(valid=nuc.area.between(area_rng["area_min"], area_rng["area_max"]))
        by_nuc = dict(tuple(nuc.groupby("image_filename")))
        for k, (f, g) in enumerate(sorted(ann.groupby("image_filename"), key=lambda t: t[0])):
            m = load_mask(f)
            self.imgs.append(load_image(f)); self.masks.append((m > 0).astype(np.uint8) if m is not None else np.zeros((S, S), np.uint8))
            P = to_geom(g[["x", "y"]].to_numpy())
            self.P.append(P); self.nucstart.append(nucleus_starts(f, P, by_nuc.get(f), m)); self.img_idx.append(np.full(len(P), k))
        self.P = np.concatenate(self.P); self.nucstart = np.concatenate(self.nucstart); self.img_idx = np.concatenate(self.img_idx)

    def __len__(self):
        return len(self.P)


# Tạo điểm xuất phát bị lệch cố ý, để mô hình học cách kéo về đúng tâm.
def sample_offsets(n, pool, idx, det_err, mix, rng):
    """Độ lệch điểm xuất phát so với GT (toạ độ hình học), trộn det / nuc / uni."""
    src = rng.choice(3, size=n, p=np.asarray(mix) / np.sum(mix))
    off = np.zeros((n, 2))
    k = src == 0
    off[k] = det_err[rng.integers(len(det_err), size=k.sum())] if len(det_err) else rng.normal(0, 4.0, (k.sum(), 2))
    k = src == 1
    ns = pool.nucstart[idx[k]] - pool.P[idx[k]]
    bad = np.isnan(ns).any(1)                                     # GT không có nhân hợp lệ -> dùng lỗi detector
    ns[bad] = det_err[rng.integers(len(det_err), size=bad.sum())] if len(det_err) else rng.normal(0, 4.0, (bad.sum(), 2))
    off[k] = ns
    k = src == 2
    off[k] = rng.uniform(-25, 25, (k.sum(), 2))
    return off


# Gom một lô mẫu, kèm lật/xoay ngẫu nhiên và làm nhiễu mask.
def make_batch(pool, idx, off, device, rng=None, train=True):
    """Crop tại (GT + off). Trả rgb, mask, đích (dx, dy) = GT - điểm xuất phát (đã biến đổi theo lật/xoay)."""
    rgbs, masks = [], []
    starts = pool.P[idx] + off
    for k in np.unique(pool.img_idx[idx]):
        sel = np.flatnonzero(pool.img_idx[idx] == k)
        r, m = refiner_inputs(pool.imgs[k], pool.masks[k], starts[sel], device)
        rgbs.append((sel, r, m))
    B = len(idx)
    rgb = torch.zeros(B, 3, REFINE_CROP, REFINE_CROP, device=device); mask = torch.zeros(B, 1, REFINE_CROP, REFINE_CROP, device=device)
    for sel, r, m in rgbs:
        s = torch.as_tensor(sel, device=device); rgb[s] = r; mask[s] = m
    tgt = -off.copy()
    if train:
        ks = rng.integers(8, size=B)
        for k in range(8):
            s = np.flatnonzero(ks == k)
            if len(s) == 0 or k == 0:
                continue
            st = torch.as_tensor(s, device=device)
            rgb[st] = dihedral_tensor(rgb[st], k); mask[st] = dihedral_tensor(mask[st], k)
            tgt[s] = dihedral_vec(tgt[s], k)
        drop = torch.as_tensor(rng.random(B) < 0.3, device=device)                    # mask dropout 30 %
        warp = torch.as_tensor((rng.random(B) < 0.2), device=device) & ~drop         # làm méo mask 20 %
        if warp.any():
            mw = mask[warp]
            ksz = int(rng.choice([3, 5]))
            mw = F.max_pool2d(mw, ksz, 1, ksz // 2) if rng.random() < 0.5 else -F.max_pool2d(-mw, ksz, 1, ksz // 2)   # nở / co
            sh = rng.integers(-3, 4, size=2)
            mask[warp] = torch.roll(mw, shifts=(int(sh[1]), int(sh[0])), dims=(2, 3))
        mask[drop] = 0
    return rgb, mask, torch.as_tensor(tgt, dtype=torch.float32, device=device)


# KHỐI 3. LOSS: sai số toạ độ cộng với độ không chồng khít của khung.
def loss_fn(dx, dy, tgt):
    ex, ey = dx - tgt[:, 0], dy - tgt[:, 1]
    return (ex.abs() + ey.abs()).mean() + (1 - iou_fixed(ex, ey, EVAL_BOX)).mean()


@torch.no_grad()
# Đo trên val: tâm trước và sau hiệu chỉnh lệch bao nhiêu.
def evaluate(net, pool, idx, off, device, bs):
    net.eval()
    errs = []
    for i in range(0, len(idx), bs):
        rgb, mask, tgt = make_batch(pool, idx[i:i + bs], off[i:i + bs], device, train=False)
        dx, dy, _ = net.offset(net(rgb, mask))
        errs.append(torch.stack([dx - tgt[:, 0], dy - tgt[:, 1]], 1).cpu().numpy())
    e = np.concatenate(errs); e0 = off
    iou = iou_fixed(e[:, 0], e[:, 1], EVAL_BOX); iou0 = iou_fixed(e0[:, 0], e0[:, 1], EVAL_BOX)
    d = np.hypot(e[:, 0], e[:, 1]); d0 = np.hypot(e0[:, 0], e0[:, 1])
    return dict(iou=float(iou.mean()), iou_before=float(iou0.mean()), med=float(np.median(d)), med_before=float(np.median(d0)),
                le26=float(np.mean((np.abs(e) <= 2.6).all(1))), le26_before=float(np.mean((np.abs(e0) <= 2.6).all(1))))


# KHỐI 4. HUẤN LUYỆN, lưu mô hình tốt nhất trên val.
def main(a):
    rng = np.random.default_rng(SEED); torch.manual_seed(SEED)
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    ann = load_annotations()
    if a.limit_images:
        keep = set(sorted(ann[ann.split == "train"].image_filename.unique())[:a.limit_images]) | \
               set(sorted(ann[ann.split == "val"].image_filename.unique())[:max(2, a.limit_images // 4)])
        ann = ann[ann.image_filename.isin(keep)]
    nuc = pd.read_csv(WORK / "nuclei.csv")
    area_rng = json.loads((WORK / "nuclei_area_range.json").read_text())
    tr_pool = Pool(ann[ann.split == "train"], nuc, area_rng); va_pool = Pool(ann[ann.split == "val"], nuc, area_rng)
    det_err = np.zeros((0, 2))
    if a.cells and (WORK / a.cells).exists():
        det_err = match_errors(pd.read_csv(WORK / a.cells), ann[ann.split == "train"])
        print(f"lỗi detector thật: {len(det_err)} cặp, median |e| = {np.median(np.hypot(*det_err.T)):.2f} px")
    else:
        print("không có --cells: lỗi detector giả lập bằng Gauss σ = 4 px")
    print(f"train {len(tr_pool)} GT / val {len(va_pool)} GT; có điểm xuất phát từ nhân: "
          f"{np.mean(~np.isnan(tr_pool.nucstart).any(1)):.1%} (train)")
    va_idx = np.arange(len(va_pool)); va_off = sample_offsets(len(va_idx), va_pool, va_idx, det_err, a.mix, np.random.default_rng(SEED + 1))

    net = RefinerUNet(pretrained=not a.no_pretrained).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.steps or max(1, len(tr_pool) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps, pct_start=0.1)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    out_dir = OUT_DIR if a.name == "refiner" else WORK / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    log, best = [], -1
    for ep in range(a.epochs):
        net.train(); t0 = time.time(); tot = 0.0
        for _ in range(steps):
            idx = rng.integers(len(tr_pool), size=a.batch)
            off = sample_offsets(a.batch, tr_pool, idx, det_err, a.mix, rng)
            rgb, mask, tgt = make_batch(tr_pool, idx, off, dev, rng, train=True)
            with torch.autocast(dev.type, enabled=use_amp):
                logits = net(rgb, mask)
            dx, dy, _ = net.offset(logits)
            loss = loss_fn(dx, dy, tgt)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        ev = evaluate(net, va_pool, va_idx, va_off, dev, a.batch * 2)
        log.append(dict(epoch=ep + 1, loss=tot / steps, **ev, sec=time.time() - t0))
        print(f"ep {ep + 1:3d} loss {tot / steps:.3f} | val IoU {ev['iou_before']:.3f} -> {ev['iou']:.3f}  "
              f"median {ev['med_before']:.2f} -> {ev['med']:.2f} px  |lệch|<=2.6 {ev['le26_before']:.3f} -> {ev['le26']:.3f}  ({time.time() - t0:.0f}s)")
        if ev["iou"] > best:
            best = ev["iou"]
            torch.save(dict(state=net.state_dict(), args=vars(a), val=ev), out_dir / "best.pt")
        pd.DataFrame(log).to_csv(out_dir / "log.csv", index=False)
    print("->", out_dir / "best.pt", f"(val IoU tốt nhất {best:.4f})")


# Đọc tham số dòng lệnh.
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="fused.csv", help="file detection (toạ độ hình học) trong RIVA3_WORK để lấy phân bố lỗi thật")
    ap.add_argument("--mix", type=float, nargs=3, default=[0.4, 0.3, 0.3], help="tỉ lệ det / nuc / uni")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--steps", type=int, default=0, help="0 = số GT / batch")
    ap.add_argument("--batch", type=int, default=128); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--limit_images", type=int, default=0)
    ap.add_argument("--name", default="refiner", help="thư mục kết quả trong RIVA3_WORK (để chạy song song nhiều cấu hình)")
    main(ap.parse_args())
