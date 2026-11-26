"""TẦNG 2 · hàm dùng chung: StainNet, UNI2-h, crop 3 cỡ -> token, ảnh xám + FFT, đặc trưng hình thái.
Mọi crop đi qua extract_patches (tâm thực, dưới pixel, pad trắng) rồi to224 (MỘT hàm resize duy nhất cho train và suy luận).
"""
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import S, UNI2_DIR, STAINNET_CKPT, CROP_NUC, CROP_CELL, CROP_CTX, VIT_IN, GRID, NUC_START_PX, WORK
from geom import extract_patches, dihedral_tensor

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CROPS = (CROP_NUC, CROP_CELL, CROP_CTX)


# ---------------- StainNet (chuẩn hoá màu cả ảnh trước khi crop) ----------------
class StainNet(nn.Module):
    def __init__(self, n_channel=32):
        super().__init__()
        self.rgb_trans = nn.Sequential(nn.Conv2d(3, n_channel, 1), nn.ReLU(True), nn.Conv2d(n_channel, n_channel, 1), nn.ReLU(True),
                                       nn.Conv2d(n_channel, 3, 1))

    def forward(self, x):
        return self.rgb_trans(x)


_STAIN = None


def stainnet_normalize(img, device="cpu"):
    """uint8 (H, W, 3) -> uint8 (H, W, 3)."""
    global _STAIN
    if _STAIN is None:
        _STAIN = StainNet().eval()
        _STAIN.load_state_dict(torch.load(STAINNET_CKPT, map_location="cpu"))
    net = _STAIN.to(device)
    with torch.no_grad():
        x = torch.from_numpy(np.array(img)).to(device).float().permute(2, 0, 1)[None] / 255
        y = (net((x - 0.5) / 0.5) * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    return (y * 255).round().astype(np.uint8)


# ---------------- backbone ----------------
def load_backbone(name="uni2-h", device="cuda"):
    """uni2-h: UNI2-h (ViT-H/14, 1536 chiều, 8 register token), fp16, đóng băng.
    tiny: ViT nhỏ khởi tạo ngẫu nhiên, CHỈ để chạy thử code trên máy yếu (cùng giao diện)."""
    import timm
    if name == "tiny":
        m = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0, dynamic_img_size=True)
    else:
        kw = dict(model_name="vit_giant_patch14_224", img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5,
                  embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
                  act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True)
        with torch.device(device):
            m = timm.create_model(pretrained=False, **kw)
        m.load_state_dict(torch.load(UNI2_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True), strict=True)
    m = m.to(device).eval()
    if device != "cpu":
        m = m.half()
    for p in m.parameters():
        p.requires_grad = False
    return m


def to224(x):
    """(N, C, h, w) float trong [0, 1] -> (N, C, 224, 224). DUY NHẤT một cách resize cho mọi crop, mọi bước."""
    return F.interpolate(x, size=(VIT_IN, VIT_IN), mode="bilinear", antialias=True, align_corners=False)


@torch.no_grad()
def encode(model, x224, valid224, grid=GRID):
    """x224: (N, 3, 224, 224) [0, 1]; valid224: (N, 1, 224, 224). Trả cls (N, D), tok (N, grid², D), tok_valid (N, grid²) bool."""
    return encode_tokens(model, x224, valid224, grid)


def encode_tokens(model, x224, valid224, grid=GRID):
    """Như encode nhưng KHÔNG tắt gradient (t34 train LoRA trong UNI2-h)."""
    dt = next(model.parameters()).dtype
    x = ((x224 - MEAN.to(x224)) / STD.to(x224)).to(dt)
    t = model.forward_features(x)                                      # (N, prefix + P, D), đã qua norm cuối
    npt = model.num_prefix_tokens
    n = int(round((t.shape[1] - npt) ** 0.5))
    p = t[:, npt:].reshape(len(x), n, n, -1).permute(0, 3, 1, 2).float()
    tok = F.adaptive_avg_pool2d(p, grid).flatten(2).transpose(1, 2)    # (N, grid², D)
    tv = F.adaptive_avg_pool2d(valid224.float(), grid).flatten(1) > 0.5
    return t[:, 0].float(), tok, tv


def crops_224(img_stain, xy, variant=0, device="cpu"):
    """Ảnh đã StainNet + tâm (toạ độ hình học) -> {cỡ: (x224 (N, 3, 224, 224), valid224 (N, 1, 224, 224))} + crop 128 uint8 (N, 128, 128, 3).
    Lật/xoay áp lên crop quanh tâm crop (chính xác), TRƯỚC khi resize."""
    out, raw128 = {}, None
    for c in CROPS:
        p, v = extract_patches(img_stain, xy, c, fill=255.0, device=device)
        if variant:
            p, v = dihedral_tensor(p, variant), dihedral_tensor(v, variant)
        if c == CROP_CELL:
            raw128 = p.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        out[c] = (to224(p / 255.0), to224(v))
    return out, raw128


@torch.no_grad()
def tokens_for(model, img_stain, xy, variant=0, device="cuda", bs=64):
    """Mọi tế bào của 1 ảnh -> dict: tok_n/tok_c/tok_x (N, G², D) fp16, val_n/val_c/val_x (N, G²), cls (N, D) fp16, crop128 uint8."""
    res = {k: [] for k in ("tok_n", "tok_c", "tok_x", "val_n", "val_c", "val_x", "cls", "crop128")}
    for i in range(0, len(xy), bs):
        cr, raw = crops_224(img_stain, xy[i:i + bs], variant, device)
        for c, kt, kv in ((CROP_NUC, "tok_n", "val_n"), (CROP_CELL, "tok_c", "val_c"), (CROP_CTX, "tok_x", "val_x")):
            cls, tok, tv = encode(model, *cr[c])
            res[kt].append(tok.half().cpu().numpy()); res[kv].append(tv.cpu().numpy())
            if c == CROP_CELL:
                res["cls"].append(cls.half().cpu().numpy())
        res["crop128"].append(raw)
    return {k: np.concatenate(v) for k, v in res.items()}


# ---------------- ảnh xám + FFT (đầu vào ResNet-18) ----------------
def gray_fft(crop128):
    """crop128: uint8 tensor (B, 128, 128, 3) -> (B, 2, 128, 128) float: [ảnh xám chuẩn hoá, log|FFT| chuẩn hoá] (theo từng mẫu)."""
    x = crop128.float().permute(0, 3, 1, 2) / 255.0
    g = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])
    g = g - g.mean((1, 2), keepdim=True)
    f = torch.log1p(torch.fft.fftshift(torch.fft.fft2(g).abs(), dim=(-2, -1)))
    z = lambda t: (t - t.mean((1, 2), keepdim=True)) / (t.std((1, 2), keepdim=True) + 1e-6)
    return torch.stack([z(g), z(f)], 1)


# ---------------- đặc trưng hình thái (mask CellposeSAM) ----------------
MORPH_COLS = ["log_area", "circularity", "solidity", "eccentricity", "log_perimeter", "dist_centroid"]
MORPH_DIM = len(MORPH_COLS) + 1                                         # + cờ có mask


def morph_raw(xy, m, nuc_img):
    """Mỗi tâm: nhân chứa điểm (mask instance tại pixel đó) hoặc tâm khối gần nhất <= 10 px. Trả (N, 6) và cờ has_mask (N,)."""
    out = np.zeros((len(xy), len(MORPH_COLS)), np.float32); has = np.zeros(len(xy), bool)
    if m is None or nuc_img is None or len(nuc_img) == 0 or len(xy) == 0:
        return out, has
    t = nuc_img.set_index("nuc_id")
    C = t[["cx", "cy"]].to_numpy()
    ids = m[np.clip(np.floor(xy[:, 1]).astype(int), 0, S - 1), np.clip(np.floor(xy[:, 0]).astype(int), 0, S - 1)]
    for k, i in enumerate(ids):
        if not (i > 0 and i in t.index):
            d = np.hypot(C[:, 0] - xy[k, 0], C[:, 1] - xy[k, 1]); j = int(np.argmin(d))
            if d[j] > NUC_START_PX:
                continue
            i = t.index[j]
        r = t.loc[i]
        out[k] = (np.log(r.area), r.circularity, r.solidity, r.eccentricity, np.log(max(r.perimeter, 1.0)),
                  np.hypot(r.cx - xy[k, 0], r.cy - xy[k, 1]) / 10.0)
        has[k] = True
    return out, has


MORPH_STATS = WORK / "morph_stats.json"


def morph_features(raw, has):
    """Chuẩn hoá z-score theo thống kê train (morph_stats.json) + cờ; tế bào không ghép được mask -> 0 và cờ = 0."""
    st = json.loads(MORPH_STATS.read_text())
    z = (raw - np.array(st["mean"], np.float32)) / np.array(st["std"], np.float32)
    z[~has] = 0
    return np.concatenate([z, has[:, None].astype(np.float32)], 1).astype(np.float32)
