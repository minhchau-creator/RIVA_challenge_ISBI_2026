"""T127 · DETECTOR TÂM NHÂN KIỂU HieraNuc (Stage 1) cho RIVA — thay RT-DETR, TỰ HUẤN LUYỆN chỉ trên RIVA train (val sạch để đánh giá).
Kiến trúc (theo HieraNuc, viết lại vì code gốc chưa công bố):
  ConvNeXt (timm, pretrain ImageNet) -> C1..C4 (stride 4/8/16/32) -> Transformer encoder 2 lớp trên C4 (+ mã hoá vị trí sin 2D)
  -> FPN top-down: P_i = R_i(φ_i(C_i) + Up(P_{i+1})), R = depthwise 3×3 + pointwise 1×1 -> upsample P1 -> bản đồ stride 2
  -> 2 head: heatmap tâm (sigmoid, focal loss kiểu CenterNet, đỉnh Gauss σ) + offset dưới ô (L1).
Gán mục tiêu CÓ XÉT VA CHẠM: nhiều tâm rơi cùng 1 ô lưới -> gán Hungarian mỗi tâm vào 1 ô RIÊNG trong bán kính 2.5 ô (như HieraNuc Eq. 4).
Suy luận: max-pool 3×3 tìm đỉnh, top-K, toạ độ = 2·(ô + offset + 0.5) (toạ độ HÌNH HỌC), điểm = giá trị heatmap -> <WORK>/raw_<name>.csv (như t13).
Augment: 8 phép lật / xoay + jitter màu nhẹ. Nhãn thưa (bác sĩ không gán hết) -> mô hình học luôn 'thói quen gán nhãn' (như RT-DETR).
Chạy:  python -u src/ablation_study/t127_heatnuc.py train --name heatnuc_cnb --epochs 60
       python -u src/ablation_study/t127_heatnuc.py predict --name heatnuc_cnb --splits train val test final
"""
import argparse
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from config import WORK, OUT, SEED, load_annotations, load_image, images_of, to_geom

S, STRIDE = 1024, 2
G = S // STRIDE
RUNS = WORK / "heatnuc_runs"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---------------- mô hình ----------------
def sine_pos(h, w, d, dev):
    y, x = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32), torch.arange(w, device=dev, dtype=torch.float32), indexing="ij")
    k = torch.arange(d // 4, device=dev, dtype=torch.float32); f = 1.0 / (10000 ** (k / (d // 4)))
    pe = torch.cat([torch.sin(x[..., None] * f), torch.cos(x[..., None] * f), torch.sin(y[..., None] * f), torch.cos(y[..., None] * f)], -1)
    return pe.view(1, h * w, d)


class Refine(nn.Sequential):
    def __init__(self, c):
        super().__init__(nn.Conv2d(c, c, 3, padding=1, groups=c), nn.BatchNorm2d(c), nn.GELU(), nn.Conv2d(c, c, 1), nn.BatchNorm2d(c), nn.GELU())


def _unfold_to_official(w):
    """mmdet PatchMerging (nn.Unfold) -> thứ tự kênh gốc của Swin / timm (đảo của swin_converter trong mmdet)."""
    if w.dim() == 2:                                                           # reduction.weight (out, 4C)
        o, i = w.shape; return w.reshape(o, i // 4, 4).transpose(1, 2)[:, [0, 2, 1, 3], :].reshape(o, i)
    i = w.shape[0]; return w.reshape(i // 4, 4).transpose(0, 1)[[0, 2, 1, 3], :].reshape(i)   # norm (4C,)


def det_backbone_state(path, kind):
    """Lấy trọng số BACKBONE từ checkpoint detector (mmdet: ConvNeXt Cascade Mask R-CNN COCO / Co-DINO Swin-L O365->COCO), đổi tên sang timm features_only."""
    import re
    ck = torch.load(path, map_location="cpu", weights_only=False); sd = ck.get("state_dict", ck.get("model", ck))
    sd = {k[9:]: v for k, v in sd.items() if k.startswith("backbone.")}; out = {}
    for k, v in sd.items():
        if re.match(r"norm\d", k):                                             # LayerNorm đầu ra riêng của detector -> bỏ
            continue
        if kind == "convnext":
            k = re.sub(r"^downsample_layers\.0\.", "stem_", k)
            k = re.sub(r"^downsample_layers\.(\d)\.", r"stages_\1.downsample.", k)
            k = re.sub(r"^stages\.(\d)\.(\d+)\.", r"stages_\1.blocks.\2.", k)
            k = k.replace("dwconv", "conv_dw").replace("pwconv1", "mlp.fc1").replace("pwconv2", "mlp.fc2")
        else:                                                                  # swin (mmdet v3)
            k = k.replace("patch_embed.projection", "patch_embed.proj").replace("attn.w_msa.", "attn.").replace("ffn.layers.0.0", "mlp.fc1").replace("ffn.layers.1", "mlp.fc2")
            m = re.match(r"^stages\.(\d)\.downsample\.(norm|reduction)\.(weight|bias)$", k)
            if m:                                                              # mmdet: downsample CUỐI stage i  <-> timm: ĐẦU stage i+1
                v = _unfold_to_official(v); k = f"layers_{int(m.group(1)) + 1}.downsample.{m.group(2)}.{m.group(3)}"
            else:
                k = re.sub(r"^stages\.(\d)\.", r"layers_\1.", k)
            if k.endswith("relative_position_index"):
                continue
        out[k] = v
    return out


class HeatNuc(nn.Module):
    def __init__(self, backbone="convnext_base.fb_in22k_ft_in1k", d=256, pretrained=True, grad_ckpt=False, det_init="", freeze=0):
        super().__init__()
        import timm
        self.nhwc = backbone.startswith("swin")
        kw = dict(img_size=S) if self.nhwc else {}
        self.bb = timm.create_model(backbone, pretrained=pretrained and not det_init, features_only=True, out_indices=(0, 1, 2, 3), **kw)
        if det_init:                                                           # backbone đã học PHÁT HIỆN (COCO / O365 -> COCO)
            sd = det_backbone_state(det_init, "swin" if self.nhwc else "convnext"); own = self.bb.state_dict()
            ok = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
            miss = [k for k in own if k not in ok and not k.endswith(("relative_position_index", "attn_mask"))]
            self.bb.load_state_dict(ok, strict=False)
            print(f"[heatnuc] backbone từ detector {det_init}: nạp {len(ok)}/{len(own)} tensor | thiếu {len(miss)} {miss[:4]} | thừa {len(sd) - len(ok)} {[k for k in sd if k not in ok][:4]}", flush=True)
            assert len(miss) <= 2, "nạp backbone detector thiếu nhiều tensor -> kiểm tra đổi tên key"
        if grad_ckpt and hasattr(self.bb, "set_grad_checkpointing"):           # tiết kiệm VRAM (tính lại activation khi backward)
            self.bb.set_grad_checkpointing(True)
        if freeze:                                                             # đóng băng stem + `freeze` tầng đầu (giữ đặc trưng pretrain, giảm overfit)
            pre = ["stem", "patch_embed"] + [f"stages_{i}." for i in range(freeze)] + [f"layers_{i}." for i in range(freeze)]
            for n, p_ in self.bb.named_parameters():
                if any(n.startswith(x) for x in pre):
                    p_.requires_grad_(False)
        ch = self.bb.feature_info.channels()
        self.lat = nn.ModuleList([nn.Conv2d(c, d, 1) for c in ch])
        self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 4 * d, 0.1, batch_first=True, norm_first=True), 2)
        self.ref = nn.ModuleList([Refine(d) for _ in ch])
        self.up = nn.Sequential(nn.ConvTranspose2d(d, d // 2, 2, stride=2), nn.BatchNorm2d(d // 2), nn.GELU(), Refine(d // 2))
        self.hm = nn.Sequential(nn.Conv2d(d // 2, d // 2, 3, padding=1), nn.GELU(), nn.Conv2d(d // 2, 1, 1))
        self.off = nn.Sequential(nn.Conv2d(d // 2, d // 2, 3, padding=1), nn.GELU(), nn.Conv2d(d // 2, 2, 1))
        nn.init.constant_(self.hm[-1].bias, -4.6)                              # p ban đầu ~ 0.01 (như CenterNet)

    def forward(self, x):
        cs = self.bb((x - MEAN.to(x)) / STD.to(x))
        if self.nhwc:
            cs = [c.permute(0, 3, 1, 2).contiguous() for c in cs]
        f4 = self.lat[3](cs[3]); b, d, h, w = f4.shape
        t = f4.flatten(2).transpose(1, 2); t = self.tr(t + sine_pos(h, w, d, x.device)); p = self.ref[3](t.transpose(1, 2).view(b, d, h, w))
        for i in (2, 1, 0):
            p = self.ref[i](self.lat[i](cs[i]) + F.interpolate(p, size=cs[i].shape[-2:], mode="bilinear", align_corners=False))
        p = self.up(p)                                                         # stride 4 -> 2
        return self.hm(p), self.off(p)


# ---------------- dữ liệu ----------------
def dihedral(img, xy, k):
    """img (H, W, 3); xy (n, 2) hình học. k%4 lần xoay 90° (np.rot90) + lật ngang nếu k >= 4. (x, y) -> (y, W − x) mỗi lần xoay."""
    W = img.shape[1]
    if k >= 4:
        img = img[:, ::-1]; xy = np.c_[W - xy[:, 0], xy[:, 1]]
    for _ in range(k % 4):
        img = np.rot90(img); xy = np.c_[xy[:, 1], W - xy[:, 0]]
    return np.ascontiguousarray(img), xy


def targets(xy, sigma):
    """Heatmap Gauss (G, G), chỉ số ô gán (n, 2) [hàng, cột], offset (n, 2) — gán CÓ XÉT VA CHẠM (Hungarian, mỗi tâm 1 ô riêng trong 2.5 ô)."""
    u = xy / STRIDE - 0.5; n = len(u); hm = np.zeros((G, G), np.float32)
    if n == 0:
        return hm, np.zeros((0, 2), int), np.zeros((0, 2), np.float32)
    base = np.round(u).astype(int); cells = {}
    for i in range(n):
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                c = (base[i, 1] + dy, base[i, 0] + dx)
                if 0 <= c[0] < G and 0 <= c[1] < G:
                    cells.setdefault(c, len(cells))
    cl = np.array(list(cells.keys())); cost = np.full((n, len(cl)), 1e6)
    for i in range(n):
        d = np.abs(cl[:, ::-1] - u[i]); ok = (d <= 2.5).all(1); cost[i, ok] = (d[ok] ** 2).sum(1)
    r, c = linear_sum_assignment(cost); asg = np.zeros((n, 2), int); asg[r] = cl[c]
    off = (u[:, ::-1] - asg).astype(np.float32)[:, ::-1]                    # (dx, dy)
    yy, xx = np.mgrid[0:G, 0:G]
    for i in range(n):
        cy, cx = asg[i]; y0, y1, x0, x1 = max(cy - 3 * sigma, 0), min(cy + 3 * sigma + 1, G), max(cx - 3 * sigma, 0), min(cx + 3 * sigma + 1, G)
        g = np.exp(-((yy[y0:y1, x0:x1] - cy) ** 2 + (xx[y0:y1, x0:x1] - cx) ** 2) / (2 * sigma ** 2)); hm[y0:y1, x0:x1] = np.maximum(hm[y0:y1, x0:x1], g)
        hm[cy, cx] = 1.0
    return hm, asg, off


def scale_crop(img, xy, lo, hi):
    """Đa tỉ lệ kiểu Kong: phóng / thu ảnh hệ số s ~ logU(lo, hi) rồi CẮT (s > 1) hoặc ĐỆM màu trung bình (s < 1) về đúng S × S,
    chỉ giữ tâm GT nằm TRONG vùng cắt (crop giữ tâm: không học từ nửa tế bào)."""
    from PIL import Image
    s = float(np.exp(np.random.uniform(np.log(lo), np.log(hi)))); H, W = img.shape[:2]
    if abs(s - 1) < 0.02:
        return img, xy
    nh, nw = int(round(H * s)), int(round(W * s)); im = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR)); p = xy * np.array([nw / W, nh / H])
    if s > 1:
        y0, x0 = np.random.randint(0, nh - H + 1), np.random.randint(0, nw - W + 1); im = im[y0:y0 + H, x0:x0 + W]; p = p - [x0, y0]
    else:
        cv = np.empty((H, W, 3), np.uint8); cv[:] = img.reshape(-1, 3).mean(0).astype(np.uint8)
        oy, ox = np.random.randint(0, H - nh + 1), np.random.randint(0, W - nw + 1); cv[oy:oy + nh, ox:ox + nw] = im; im = cv; p = p + [ox, oy]
    k = (p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)
    return np.ascontiguousarray(im), p[k]


class DS(torch.utils.data.Dataset):
    def __init__(self, names, pts, train, sigma, scale=None, strong=False):
        self.names, self.pts, self.train, self.sigma, self.scale, self.strong = names, pts, train, sigma, scale, strong

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        img = load_image(self.names[i]); xy = self.pts.get(self.names[i], np.zeros((0, 2)))
        if self.train:
            img, xy = dihedral(img, xy, np.random.randint(8))
            if self.scale and np.random.rand() < 0.7:
                img, xy = scale_crop(img, xy, *self.scale)
        x = torch.from_numpy(img).permute(2, 0, 1).float() / 255
        if self.train and self.strong:                                         # màu mạnh: lệch kênh (giả lập nhuộm), sáng / tương phản, gamma
            x = x * torch.empty(3, 1, 1).uniform_(0.9, 1.1); mu = x.mean()
            x = ((x - mu) * np.random.uniform(0.8, 1.2) + mu * np.random.uniform(0.85, 1.15)).clamp(1e-4, 1) ** np.random.uniform(0.8, 1.25)
        elif self.train:
            x = (x * np.random.uniform(0.9, 1.1) + np.random.uniform(-0.05, 0.05)).clamp(0, 1)
        hm, asg, off = targets(xy, self.sigma); m = np.zeros((300, 3), np.float32); k = min(len(asg), 300)
        m[:k, 0], m[:k, 1], m[:k, 2] = asg[:k, 0], asg[:k, 1], 1
        o = np.zeros((300, 2), np.float32); o[:k] = off[:k]
        return x, torch.from_numpy(hm)[None], torch.from_numpy(m), torch.from_numpy(o)


def focal(pred, gt):
    p = pred.sigmoid().clamp(1e-4, 1 - 1e-4); pos = gt.eq(1).float(); neg = 1 - pos
    lp = torch.log(p) * (1 - p) ** 2 * pos; ln = torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * neg
    return -(lp.sum() + ln.sum()) / pos.sum().clamp(min=1)


def off_loss(off, m, o):
    b = torch.arange(off.shape[0], device=off.device)[:, None].expand(-1, m.shape[1])
    pr = off[b, :, m[..., 0].long(), m[..., 1].long()]                     # (B, 300, 2)
    w = m[..., 2:3]
    return (F.l1_loss(pr, o, reduction="none") * w).sum() / w.sum().clamp(min=1)


def gt_points(split):
    ann = load_annotations(); ann = ann[ann.split == split]; xy = to_geom(ann[["x", "y"]].to_numpy())
    return {f: xy[idx] for f, idx in ann.groupby("image_filename").indices.items()}


def peaks(h, o, thr, topk):
    """h (G, G) xác suất, o (2, G, G) offset -> toạ độ hình học + điểm của top-K đỉnh max-pool."""
    ht = torch.from_numpy(np.ascontiguousarray(h))[None, None]
    pk = (ht == F.max_pool2d(ht, 3, 1, 1)) & (ht > thr); ys, xs = np.nonzero(pk[0, 0].numpy())
    sc = h[ys, xs]; k = np.argsort(-sc)[:topk]; ys, xs, sc = ys[k], xs[k], sc[k]
    return STRIDE * (xs + o[0, ys, xs] + 0.5), STRIDE * (ys + o[1, ys, xs] + 0.5), sc


_GT0 = None


def evaluate(m, vl, names, a, dev):
    """Loss val + AP KHÔNG phân lớp mAP50-95 (bộ chấm chính thức, box 100, 100 điểm / ảnh, như t113) + recall@15 px.
    Nhãn thưa -> loss val (focal) tăng khi mô hình TỰ TIN hơn trên tế bào thật không được gán, nhưng xếp hạng (AP) vẫn có thể tốt lên -> chọn checkpoint theo AP."""
    global _GT0
    from scipy.spatial import cKDTree
    from config import ANN_DIR, to_label
    from t51_submit import official_map
    if _GT0 is None:
        g = pd.read_csv(ANN_DIR / "val.csv"); _GT0 = (g[["image_filename", "x", "y", "width", "height"]].assign(**{"class": 0}), g)
    m.eval(); v, rows, k = 0.0, [], 0
    with torch.no_grad():
        for x, hm, mm, o in vl:
            x, hm, mm, o = x.to(dev), hm.to(dev), mm.to(dev), o.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ph, po = m(x)
            v += (focal(ph.float(), hm) + a.off_w * off_loss(po.float(), mm, o)).item()
            H, O = ph.float().sigmoid().cpu().numpy(), po.float().cpu().numpy()
            for b in range(len(x)):
                px, py, sc = peaks(H[b, 0], O[b], 0.001, 100); rows += [(names[k], x_, y_, s_) for x_, y_, s_ in zip(px, py, sc)]; k += 1
    d = pd.DataFrame(rows, columns=["image_filename", "x", "y", "score"]); g0, g = _GT0
    lab = to_label(d[["x", "y"]].to_numpy(float))
    pr = pd.DataFrame(dict(image_filename=d.image_filename, x=lab[:, 0], y=lab[:, 1], width=100.0, height=100.0, conf=d.score, **{"class": 0}))
    r = official_map(pr, g0); gxy = to_geom(g[["x", "y"]].to_numpy()); dist = np.full(len(g), np.inf)
    for f, idx in g.groupby("image_filename").indices.items():
        t = d[d.image_filename == f][["x", "y"]].to_numpy(float)
        if len(t):
            dist[idx] = cKDTree(t).query(gxy[idx])[0]
    return v / len(vl), r["map"], r["map_50"], float(np.mean(dist <= 15))


# ---------------- train / predict ----------------
def train(a, dev):
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = RUNS / a.name; out.mkdir(parents=True, exist_ok=True)
    tr_pts, va_pts = gt_points("train"), gt_points("val")
    tr = DS(sorted(tr_pts), tr_pts, True, a.sigma, a.scale, a.strong); va = DS(sorted(va_pts), va_pts, False, a.sigma)
    tl = torch.utils.data.DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=True)
    vl = torch.utils.data.DataLoader(va, batch_size=a.bs, shuffle=False, num_workers=a.workers)
    model = HeatNuc(a.backbone, grad_ckpt=a.grad_ckpt, det_init=a.det_init, freeze=a.freeze).to(dev)
    bbp = [p for n, p in model.named_parameters() if n.startswith("bb.") and p.requires_grad]; hp = [p for n, p in model.named_parameters() if not n.startswith("bb.")]
    opt = torch.optim.AdamW([dict(params=bbp, lr=a.lr * 0.1), dict(params=hp, lr=a.lr)], weight_decay=1e-4)
    steps = a.epochs * len(tl) // a.accum; warm = min(500, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    best, t0 = -1.0, time.time()
    print(f"[heatnuc] {len(tr)} ảnh train, {len(va)} ảnh val | {a.backbone} | khởi tạo {a.det_init or 'ImageNet'} | đóng băng {a.freeze} tầng | đa tỉ lệ {a.scale} | màu mạnh {a.strong} | {a.epochs} epoch × {len(tl)} bước", flush=True)
    for ep in range(1, a.epochs + 1):
        model.train(); run = 0.0; opt.zero_grad(set_to_none=True)
        for it, (x, hm, m, o) in enumerate(tl, 1):
            x, hm, m, o = x.to(dev), hm.to(dev), m.to(dev), o.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ph, po = model(x)
            loss = focal(ph.float(), hm) + a.off_w * off_loss(po.float(), m, o)
            (loss / a.accum).backward(); run += loss.item()
            if it % a.accum == 0:                                              # cộng dồn gradient: batch hiệu dụng = bs × accum
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if ep % a.eval_every == 0 or ep == a.epochs:
            vls, ap, ap50, r15 = evaluate(model, vl, sorted(va_pts), a, dev); tag = ""
            if ap > best:                                                      # chọn theo AP không phân lớp (KHÔNG theo loss val)
                best = ap; torch.save(model.state_dict(), out / "best.pt"); tag = " *best"
            torch.save(model.state_dict(), out / "last.pt")
            print(f"[heatnuc] epoch {ep}/{a.epochs} | loss train {run / len(tl):.4f} | loss val {vls:.4f} | AP không phân lớp {ap:.4f} (AP50 {ap50:.4f}, rec15 {r15:.3f}; RT-DETR .5547){tag} | {(time.time() - t0) / 60:.1f} phút", flush=True)
    print(f"-> {out}", flush=True)


# ---------------- HN-2 · bán giám sát kiểu PWOOD (thầy EMA – trò, nhãn giả) ----------------
class UDS(torch.utils.data.Dataset):
    """Ảnh KHÔNG nhãn: trả về bản yếu (chỉ lật / xoay) cho thầy và bản mạnh (CÙNG phép hình học + màu / nhiễu mạnh) cho trò -> nhãn giả thẳng hàng."""
    def __init__(self, names):
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        img, _ = dihedral(load_image(self.names[i]), np.zeros((0, 2)), np.random.randint(8))
        w = torch.from_numpy(img).permute(2, 0, 1).float() / 255
        s = w * torch.empty(3, 1, 1).uniform_(0.9, 1.1)                        # lệch kênh màu (giả lập khác nhuộm)
        s = (s - s.mean()) * np.random.uniform(0.7, 1.3) + s.mean() * np.random.uniform(0.8, 1.2)
        s = (s + 0.03 * torch.randn_like(s)).clamp(0, 1)
        return w, s


def gauss_kernel(sigma, dev):
    r = 3 * sigma; t = torch.arange(-r, r + 1, device=dev, dtype=torch.float32); g = torch.exp(-t ** 2 / (2 * sigma ** 2))
    return (g[:, None] * g[None, :])[None, None]


def pseudo(th, to, thr, low, K):
    """Nhãn giả từ heatmap thầy (sigmoid, B×1×G×G): đỉnh max-pool > thr -> heatmap Gauss (cộng rồi kẹp 1, đỉnh = 1);
    vùng mơ hồ (thầy trong (low, thr) và xa mọi đỉnh) bị BỎ QUA trong loss; offset thầy tại đỉnh làm đích offset."""
    peak = ((th == F.max_pool2d(th, 3, 1, 1)) & (th > thr)).float()
    hm = F.conv2d(peak, K, padding=K.shape[-1] // 2).clamp(max=1.0); hm = torch.maximum(hm, peak)
    ign = ((th > low) & (th <= thr) & (hm < 0.1)).float()
    return hm, 1 - ign, peak


def focal_w(pred, gt, w):
    p = pred.sigmoid().clamp(1e-4, 1 - 1e-4); pos = gt.eq(1).float(); neg = (1 - pos) * w
    lp = torch.log(p) * (1 - p) ** 2 * pos; ln = torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * neg
    return -(lp.sum() + ln.sum()) / pos.sum().clamp(min=1)


def semi(a, dev):
    """HN-2: khởi động trò = thầy = HN-1 (best.pt; thay giai đoạn burn-in của PWOOD), mỗi bước: batch CÓ nhãn (train, loss như HN-1)
    + batch KHÔNG nhãn (ảnh --unl) với nhãn giả của thầy; thầy = EMA của trò (momentum --ema, như MCLTeacher của PWOOD).
    Lưu THẦY (ổn định hơn) -> <RUNS>/<name>/{best,last}.pt; chọn best theo loss val (val SẠCH, không dùng cho nhãn giả)."""
    import copy
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = RUNS / a.name; out.mkdir(parents=True, exist_ok=True)
    tr_pts, va_pts = gt_points("train"), gt_points("val")
    unl = sorted(set(n for s in a.unl for n in (images_of(s) if s != "train" else sorted(tr_pts))))
    assert unl, f"không có ảnh không nhãn cho {a.unl} (kiểm tra riva_env.sh / RIVA_FINAL_IMG_DIR)"
    tl = torch.utils.data.DataLoader(DS(sorted(tr_pts), tr_pts, True, a.sigma), batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=True)
    ul = torch.utils.data.DataLoader(UDS(unl), batch_size=a.bs_u, shuffle=True, num_workers=max(1, a.workers // 2), drop_last=True, persistent_workers=True)
    vl = torch.utils.data.DataLoader(DS(sorted(va_pts), va_pts, False, a.sigma), batch_size=a.bs, shuffle=False, num_workers=a.workers)
    stu = HeatNuc(a.backbone, pretrained=False, grad_ckpt=a.grad_ckpt).to(dev)
    stu.load_state_dict(torch.load(RUNS / a.init.split("/")[0] / f"{a.init.split('/')[1]}.pt", map_location=dev))
    tea = copy.deepcopy(stu).eval()
    for p in tea.parameters():
        p.requires_grad_(False)
    bbp = [p for n, p in stu.named_parameters() if n.startswith("bb.")]; hp = [p for n, p in stu.named_parameters() if not n.startswith("bb.")]
    opt = torch.optim.AdamW([dict(params=bbp, lr=a.lr * 0.1), dict(params=hp, lr=a.lr)], weight_decay=1e-4)
    K = gauss_kernel(a.sigma, dev); t0, step = time.time(), 0
    li, ui = iter(tl), iter(ul); run = dict(sup=0.0, uns=0.0, npl=0.0)
    print(f"[heatnuc] SEMI | trò/thầy từ {a.init} | {len(tl.dataset)} ảnh có nhãn, {len(unl)} ảnh không nhãn ({'+'.join(a.unl)}) | "
          f"{a.iters} bước × (bs {a.bs} + {a.bs_u}) | ema {a.ema} | ngưỡng nhãn giả {a.pl_thr} (bỏ qua ({a.pl_low}, {a.pl_thr}]) | u_w {a.u_w}", flush=True)

    def nxt(it, dl):
        try:
            return next(it), it
        except StopIteration:
            it = iter(dl); return next(it), it

    vn = sorted(va_pts); v0, a0, _, r0 = evaluate(tea, vl, vn, a, dev); best = a0
    print(f"[heatnuc] bước 0 (= HN-1) | loss val thầy {v0:.4f} | AP không phân lớp {a0:.4f} (rec15 {r0:.3f})", flush=True)
    torch.save(tea.state_dict(), out / "best.pt")
    while step < a.iters:
        stu.train(); opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            (x, hm, m, o), li = nxt(li, tl); (w, s), ui = nxt(ui, ul)
            x, hm, m, o, w, s = x.to(dev), hm.to(dev), m.to(dev), o.to(dev), w.to(dev), s.to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                th, to_ = tea(w)
            th, to_ = th.float().sigmoid(), to_.float(); phm, wm, peak = pseudo(th, to_, a.pl_thr, a.pl_low, K)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ph, po = stu(torch.cat([x, s]))
            ph, po = ph.float(), po.float(); B = x.shape[0]
            sup = focal(ph[:B], hm) + a.off_w * off_loss(po[:B], m, o)
            uns = focal_w(ph[B:], phm, wm) + a.off_w * ((po[B:] - to_).abs() * peak).sum() / (2 * peak.sum().clamp(min=1))
            loss = sup + a.u_w * min(1.0, step / max(1, a.u_ramp)) * uns
            (loss / a.accum).backward(); run["sup"] += sup.item(); run["uns"] += uns.item(); run["npl"] += peak.sum().item() / s.shape[0]
        torch.nn.utils.clip_grad_norm_(stu.parameters(), 1.0); opt.step(); step += 1
        with torch.no_grad():                                                  # thầy = EMA của trò (cả tham số lẫn buffer BN)
            for pt, ps in zip(tea.state_dict().values(), stu.state_dict().values()):
                if pt.dtype.is_floating_point:
                    pt.mul_(a.ema).add_(ps.detach(), alpha=1 - a.ema)
                else:
                    pt.copy_(ps)
        if step % a.eval_every == 0 or step == a.iters:
            n = a.eval_every * a.accum; vt, at, at50, rt = evaluate(tea, vl, vn, a, dev); tag = ""
            if at > best:
                best = at; torch.save(tea.state_dict(), out / "best.pt"); tag = " *best"
            torch.save(tea.state_dict(), out / "last.pt")
            print(f"[heatnuc] bước {step}/{a.iters} | loss có nhãn {run['sup'] / n:.4f} | loss nhãn giả {run['uns'] / n:.4f} | {run['npl'] / n:.0f} nhãn giả/ảnh | "
                  f"loss val thầy {vt:.4f} | AP thầy {at:.4f} (rec15 {rt:.3f}; HN-1 {a0:.4f}){tag} | {(time.time() - t0) / 60:.1f} phút", flush=True)
            run = dict(sup=0.0, uns=0.0, npl=0.0)
    print(f"-> {out}", flush=True)


@torch.no_grad()
def predict(a, dev):
    model = HeatNuc(a.backbone, pretrained=False).to(dev).eval(); model.load_state_dict(torch.load(RUNS / a.name / f"{a.ckpt}.pt", map_location=dev))
    names = [n for s in a.splits for n in images_of(s)]; rows = []; t0 = time.time()
    for k, f in enumerate(names):
        img = load_image(f); acc_h, acc_o = 0, 0
        for t in (range(8) if a.tta else [0]):                             # TTA: đưa heatmap về hướng gốc rồi trung bình
            im, _ = dihedral(img, np.zeros((0, 2)), t)
            x = torch.from_numpy(im).permute(2, 0, 1).float()[None].to(dev) / 255
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ph, po = model(x)
            h = ph.float().sigmoid()[0, 0].cpu().numpy(); o = po.float()[0].cpu().numpy()
            if t:                                                            # chỉ TTA heatmap (offset lấy từ bản gốc)
                for _ in range(4 - t % 4 if t % 4 else 0):
                    h = np.rot90(h)
                if t >= 4:
                    h = h[:, ::-1]
                acc_h = acc_h + h
            else:
                acc_h, acc_o = acc_h + h, o
        h = acc_h / (8 if a.tta else 1); ht = torch.from_numpy(np.ascontiguousarray(h))[None, None]
        peak = (ht == F.max_pool2d(ht, 3, 1, 1)) & (ht > a.thr); ys, xs = np.nonzero(peak[0, 0].numpy())
        sc = h[ys, xs]; o = np.argsort(-sc)[: a.topk]; ys, xs, sc = ys[o], xs[o], sc[o]
        px = STRIDE * (xs + acc_o[0, ys, xs] + 0.5); py = STRIDE * (ys + acc_o[1, ys, xs] + 0.5)
        rows += [(f, x_, y_, s_) for x_, y_, s_ in zip(px, py, sc)]
        if (k + 1) % 50 == 0 or k + 1 == len(names):
            print(f"[heatnuc] predict {k + 1}/{len(names)} ảnh | {(time.time() - t0) / 60:.1f} phút", flush=True)
    df = pd.DataFrame(rows, columns=["image_filename", "x", "y", "score"]); df.to_csv(WORK / f"raw_{a.out or a.name}.csv", index=False, float_format="%.6f")
    print(f"{len(names)} ảnh, {len(df)} điểm ({len(df) / max(1, len(names)):.0f}/ảnh) -> raw_{a.out or a.name}.csv", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for p in (sp.add_parser("train"), sp.add_parser("predict"), sp.add_parser("semi")):
        p.add_argument("--name", default="heatnuc_cnb"); p.add_argument("--backbone", default="convnext_base.fb_in22k_ft_in1k"); p.add_argument("--device", default="cuda")
    t = sp._name_parser_map["train"]
    t.add_argument("--epochs", type=int, default=60); t.add_argument("--bs", type=int, default=4); t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--accum", type=int, default=1, help="cộng dồn gradient (bs nhỏ vì VRAM): batch hiệu dụng = bs × accum")
    t.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing cho ConvNeXt (giảm VRAM, chậm hơn ~30 %%)")
    t.add_argument("--det_init", default="", help="checkpoint detector (mmdet) để lấy backbone đã học PHÁT HIỆN: ConvNeXt COCO / Co-DINO Swin-L O365->COCO")
    t.add_argument("--freeze", type=int, default=0, help="đóng băng stem + N tầng đầu backbone"); t.add_argument("--strong", action="store_true", help="augment màu mạnh")
    t.add_argument("--scale", type=float, nargs=2, default=None, metavar=("LO", "HI"), help="đa tỉ lệ + crop giữ tâm, ví dụ 0.75 1.5")
    t.add_argument("--sigma", type=int, default=2); t.add_argument("--off_w", type=float, default=1.0); t.add_argument("--eval_every", type=int, default=5); t.add_argument("--workers", type=int, default=6)
    q = sp._name_parser_map["predict"]
    q.add_argument("--ckpt", default="best"); q.add_argument("--splits", nargs="+", default=["val"]); q.add_argument("--topk", type=int, default=500)
    q.add_argument("--thr", type=float, default=0.001); q.add_argument("--tta", action="store_true"); q.add_argument("--out", default="")
    u = sp._name_parser_map["semi"]
    u.add_argument("--init", default="heatnuc_cnb/best", help="checkpoint HN-1 khởi động trò + thầy (<tên run>/<best|last>)")
    u.add_argument("--unl", nargs="+", default=["test", "final"], help="ảnh KHÔNG nhãn: test (prelim) + final [transductive]; 'train' = nhãn giả trên chính ảnh train")
    u.add_argument("--iters", type=int, default=6000); u.add_argument("--bs", type=int, default=2); u.add_argument("--bs_u", type=int, default=1, help="nhãn : không nhãn = 2 : 1 như PWOOD")
    u.add_argument("--accum", type=int, default=2); u.add_argument("--lr", type=float, default=5e-5); u.add_argument("--ema", type=float, default=0.9996)
    u.add_argument("--pl_thr", type=float, default=0.4, help="đỉnh thầy > ngưỡng -> nhãn giả dương"); u.add_argument("--pl_low", type=float, default=0.1, help="thầy trong (low, thr] -> bỏ qua")
    u.add_argument("--u_w", type=float, default=1.0); u.add_argument("--u_ramp", type=int, default=1000, help="tăng dần trọng số nhãn giả trong N bước đầu")
    u.add_argument("--grad_ckpt", action="store_true"); u.add_argument("--sigma", type=int, default=2); u.add_argument("--off_w", type=float, default=1.0)
    u.add_argument("--eval_every", type=int, default=500); u.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(); dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    {"train": train, "predict": predict, "semi": semi}[a.cmd](a, dev)
