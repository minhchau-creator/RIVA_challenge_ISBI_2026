"""CẮT VÙNG ẢNH 224 × 224 QUANH NHÂN  (hộp "Nút tế bào & vùng ảnh quanh nút" trong sơ đồ kiến trúc).

Vào:  ảnh RGB uint8 (1024, 1024, 3) và toạ độ hình học của các nút, mảng (N, 2) = (x, y).
Ra:   tensor (N, 3, 224, 224), giá trị trong [0, 1]: đầu vào của UNI2-h (tầng 2a).

Các bước cho mỗi nút:
  1. crop_around_node: cắt ô vuông 224 × 224 có tâm đúng tại nút (tâm là số lẻ nên nội suy, không lệch nửa pixel); phần ngoài ảnh tô trắng;
  2. (chỉ khi train) lật / xoay theo 1 trong 8 kiểu;
  3. chia 255, nội suy về cỡ đầu vào của UNI2-h (224 = 16 × patch 14);
  4. (chỉ khi train) đổi nhẹ độ sáng, tương phản, độ bão hoà màu.
Checkpoint lưu góc nhìn dạng chuỗi "ctx:224:224" (tên : cỡ cắt : cỡ đưa vào mạng); parse_view đọc chuỗi đó.
"""
import numpy as np
import torch
import torch.nn.functional as F

from config import WORK, load_image

RAW_IMAGE_DIR = WORK / "raw_imgs"          # bộ đệm ảnh gốc dạng .npy (đọc nhanh hơn PNG)


# ---------------------------------------------------------------------------------------------
# 1. Đọc ảnh gốc, có bộ đệm .npy
# ---------------------------------------------------------------------------------------------
def read_image_cached(image_name):
    """Ảnh RGB uint8 (1024, 1024, 3). Lần đầu đọc PNG rồi lưu .npy; các lần sau đọc .npy (mmap, không tốn RAM)."""
    cache_path = RAW_IMAGE_DIR / (image_name + ".npy")
    if cache_path.exists():
        return np.load(cache_path, mmap_mode="r")
    image = load_image(image_name)
    RAW_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, image)
    return image


def parse_view(view_string):
    """'ctx:224:224' -> (224, 224) = (cỡ cắt quanh nút, cỡ ảnh đưa vào UNI2-h)."""
    _, crop_px, input_px = view_string.split(":")
    return int(crop_px), int(input_px)


# ---------------------------------------------------------------------------------------------
# 2. Cắt MỘT ô size × size quanh MỘT nút
# ---------------------------------------------------------------------------------------------
def crop_around_node(image, center_x, center_y, size=224, fill=255.0):
    """Cắt ô size × size có tâm tại (center_x, center_y) từ ảnh RIVA 1024 × 1024.

    image: ảnh RGB uint8 (H, W, 3);  center_x, center_y: toạ độ hình học (số thực, ví dụ 515.37);
    fill: màu của phần nằm ngoài ảnh (255 = trắng, giống nền lam kính).
    Trả về mảng float32 (size, size, 3), giá trị 0..255.

    Tâm là số thực nên mép ô rơi vào giữa hai pixel: lấy vùng (size + 1) × (size + 1) có góc là số nguyên,
    rồi nội suy song tuyến tính dời đúng phần lẻ để tâm ô nằm chính xác tại (center_x, center_y)."""
    height, width = image.shape[:2]

    # Bước 1: mép trái / trên của ô (số thực), tách thành phần nguyên và phần lẻ.
    left, top = center_x - size / 2.0, center_y - size / 2.0
    x0, y0 = int(np.floor(left)), int(np.floor(top))
    fraction_x, fraction_y = np.float32(left - x0), np.float32(top - y0)

    # Bước 2: chép vùng (size + 1) × (size + 1) bắt đầu từ (x0, y0); phần nằm ngoài ảnh giữ màu fill.
    region = np.full((size + 1, size + 1, image.shape[2]), fill, np.float32)
    x_from, x_to = max(0, x0), min(width, x0 + size + 1)
    y_from, y_to = max(0, y0), min(height, y0 + size + 1)
    if x_to > x_from and y_to > y_from:
        region[y_from - y0:y_to - y0, x_from - x0:x_to - x0] = image[y_from:y_to, x_from:x_to]

    # Bước 3: nội suy song tuyến tính: mỗi pixel kết quả = trung bình có trọng số của 4 pixel lân cận.
    top_row = (1 - fraction_x) * region[:-1, :-1] + fraction_x * region[:-1, 1:]
    bottom_row = (1 - fraction_x) * region[1:, :-1] + fraction_x * region[1:, 1:]
    return (1 - fraction_y) * top_row + fraction_y * bottom_row


# ---------------------------------------------------------------------------------------------
# 3. Lật / xoay 8 kiểu: k = 0..3 xoay k lần 90°, k = 4..7 xoay (k − 4) lần rồi lật trái–phải
# ---------------------------------------------------------------------------------------------
def flip_rotate(images, k):
    """images: tensor (..., cao, rộng)."""
    images = torch.rot90(images, k % 4, dims=(-2, -1))
    return images.flip(-1) if k >= 4 else images


# ---------------------------------------------------------------------------------------------
# 4. Hàm chính: crop 224 quanh mọi nút
# ---------------------------------------------------------------------------------------------
def crop_nuclei(image, centers, crop_px=224, input_px=224, k=0, color_jitter=None):
    """image uint8 (H, W, 3); centers (N, 2) toạ độ hình học.
    k = kiểu lật / xoay (0 = giữ nguyên); color_jitter = (độ sáng, tương phản, bão hoà) hoặc None.
    Trả về tensor (N, 3, input_px, input_px) trong [0, 1]."""
    centers = np.asarray(centers, np.float64).reshape(-1, 2)
    crops = [crop_around_node(image, x, y, crop_px) for x, y in centers]               # mỗi nút một ô, ngoài ảnh = trắng
    patches = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2) if crops else torch.zeros(0, 3, crop_px, crop_px)
    if k:
        patches = flip_rotate(patches, k)
    x = F.interpolate(patches / 255.0, size=(input_px, input_px), mode="bilinear", antialias=True, align_corners=False)
    if color_jitter is not None:
        brightness, contrast, saturation = color_jitter[:3]
        x = x * brightness                                                            # độ sáng
        mean = x.mean((1, 2, 3), keepdim=True)
        x = (x - mean) * contrast + mean                                              # tương phản quanh trung bình
        gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
        x = gray + (x - gray) * saturation                                            # bão hoà (0 = ảnh xám)
    return x.clamp(0, 1)


# ---------------------------------------------------------------------------------------------
# 5. Lặp qua mọi ảnh: cắt crop cho mọi nút (để xem / kiểm tra; train và dự đoán gọi crop_nuclei theo từng batch)
# ---------------------------------------------------------------------------------------------
def crop_all_images(nodes, size=224):
    """nodes: bảng có cột image_filename, x, y (ví dụ nodes.csv, keepers.csv, bảng training_samples).
    Mỗi ảnh đọc MỘT lần, cắt mọi nút của ảnh đó. Sinh lần lượt (tên ảnh, chỉ số dòng, crops float32 (n, size, size, 3))."""
    for image_name, rows in nodes.groupby("image_filename", sort=True).indices.items():
        image = read_image_cached(image_name)
        centers = nodes[["x", "y"]].to_numpy(np.float64)[rows]
        crops = np.stack([crop_around_node(image, x, y, size) for x, y in centers])
        yield image_name, rows, crops
