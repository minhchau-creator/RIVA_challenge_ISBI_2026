"""TẦNG 2 · hàm dùng chung: nạp UNI2-h và đo đặc trưng hình thái của nhân từ mask CellposeSAM.
(Việc cắt crop 224 nằm ở t62_mslora.make_views.)
"""
# THƯ VIỆN VÀ HÀM DÙNG CHUNG
import json

import numpy as np
import torch

from config import S, UNI2_DIR, NUC_START_PX, WORK

# Giá trị chuẩn hoá màu kiểu ImageNet, đầu vào của UNI2-h cần đúng thang này.
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---------------- backbone ----------------
# KHỐI 1. Nạp mô hình nền UNI2-h (đã học trên ảnh bệnh học) và khoá trọng số, không cho học.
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


# ---------------- đặc trưng hình thái (mask CellposeSAM) ----------------
# KHỐI 2. Đo hình thái nhân từ mask: to nhỏ, tròn méo, bờ có gồ ghề không.
MORPH_COLS = ["log_area", "circularity", "solidity", "eccentricity", "log_perimeter", "dist_centroid"]
MORPH_DIM = len(MORPH_COLS) + 1                                         # + cờ có mask


# Đo 6 số cho mỗi nhân. Không tìm được mask thì đánh dấu has = False.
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


# Đưa các số đo về cùng thang (trừ trung bình, chia độ lệch chuẩn) để mạng học được.
def morph_features(raw, has):
    """Chuẩn hoá z-score theo thống kê train (morph_stats.json) + cờ; tế bào không ghép được mask -> 0 và cờ = 0."""
    st = json.loads(MORPH_STATS.read_text())
    z = (raw - np.array(st["mean"], np.float32)) / np.array(st["std"], np.float32)
    z[~has] = 0
    return np.concatenate([z, has[:, None].astype(np.float32)], 1).astype(np.float32)
