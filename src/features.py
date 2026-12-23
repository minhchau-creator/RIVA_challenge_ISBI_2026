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


# Đo 6 số hình thái cho mỗi nút. Nút nào không tìm được nhân trong mask thì has_mask = False và 6 số đo để 0.
def morph_raw(node_xy, mask, image_nuclei):
    """node_xy: (số nút, 2) toạ độ x, y của các nút trong một ảnh.
    mask: ảnh 1024 x 1024 của CellposeSAM, mỗi pixel ghi số thứ tự nhân (0 là nền).
    image_nuclei: bảng số đo của các nhân trong ảnh đó (các cột nuc_id, area, cx, cy, perimeter, ...).
    Với mỗi nút, nhân của nó là nhân phủ pixel tại vị trí nút; nếu nút rơi ra nền thì lấy nhân có trọng tâm gần nhất,
    nhưng chỉ nhận khi cách không quá NUC_START_PX (10 px).
    Trả về (measurements, has_mask): measurements có shape (số nút, 6), has_mask có shape (số nút,)."""
    number_of_nodes = len(node_xy)
    measurements = np.zeros((number_of_nodes, len(MORPH_COLS)), np.float32)
    has_mask = np.zeros(number_of_nodes, bool)
    if mask is None or image_nuclei is None or len(image_nuclei) == 0 or number_of_nodes == 0:
        return measurements, has_mask

    nuclei = image_nuclei.set_index("nuc_id")                      # tra số đo của nhân theo nuc_id
    centroids = nuclei[["cx", "cy"]].to_numpy()

    # Số thứ tự nhân tại pixel của mỗi nút (mask được tra theo [hàng = y, cột = x]; kẹp để không vượt ngoài ảnh).
    pixel_x = np.clip(np.floor(node_xy[:, 0]).astype(int), 0, S - 1)
    pixel_y = np.clip(np.floor(node_xy[:, 1]).astype(int), 0, S - 1)
    nucleus_ids = mask[pixel_y, pixel_x]

    for node_index, nucleus_id in enumerate(nucleus_ids):
        node_x, node_y = node_xy[node_index]

        # Nút rơi ra nền (hoặc nhân không có trong bảng): tìm nhân có trọng tâm gần nhất.
        if not (nucleus_id > 0 and nucleus_id in nuclei.index):
            distances = np.hypot(centroids[:, 0] - node_x, centroids[:, 1] - node_y)
            nearest = int(np.argmin(distances))
            if distances[nearest] > NUC_START_PX:
                continue                                           # không có nhân nào đủ gần: bỏ nút này
            nucleus_id = nuclei.index[nearest]

        nucleus = nuclei.loc[nucleus_id]
        distance_to_centroid = np.hypot(nucleus.cx - node_x, nucleus.cy - node_y)
        measurements[node_index] = (
            np.log(nucleus.area),                                  # log diện tích
            nucleus.circularity,                                   # độ tròn
            nucleus.solidity,                                      # độ đặc
            nucleus.eccentricity,                                  # độ lệch tâm
            np.log(max(nucleus.perimeter, 1.0)),                   # log chu vi
            distance_to_centroid / 10.0,                           # khoảng cách từ nút đến trọng tâm nhân, chia 10 cho cùng thang
        )
        has_mask[node_index] = True

    return measurements, has_mask


MORPH_STATS = WORK / "morph_stats.json"


# Đưa các số đo về cùng thang (trừ trung bình, chia độ lệch chuẩn) để mạng học được.
def morph_features(raw, has):
    """Chuẩn hoá z-score theo thống kê train (morph_stats.json) + cờ; tế bào không ghép được mask -> 0 và cờ = 0."""
    st = json.loads(MORPH_STATS.read_text())
    z = (raw - np.array(st["mean"], np.float32)) / np.array(st["std"], np.float32)
    z[~has] = 0
    return np.concatenate([z, has[:, None].astype(np.float32)], 1).astype(np.float32)
