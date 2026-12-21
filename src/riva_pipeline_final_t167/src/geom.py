"""Phép hình học dùng chung, toạ độ (x, y): lật/xoay, cắt ảnh quanh nhân, IoU.
Tự kiểm tra:  python src/geom.py
"""
import numpy as np
import torch
import torch.nn.functional as F


# ===== 1. LẬT / XOAY 8 KIỂU =====
# k = 0..3: xoay k lần 90 độ  |  k = 4..7: xoay (k - 4) lần rồi lật trái-phải

_ROT  = np.array([[0.0, 1.0], [-1.0, 0.0]])    # xoay 90 độ
_FLIP = np.array([[-1.0, 0.0], [0.0, 1.0]])    # lật trái-phải

DIHEDRAL_M = []                                # mỗi kiểu k là một ma trận 2 x 2
for k in range(8):
    M = np.linalg.matrix_power(_ROT, k % 4)
    DIHEDRAL_M.append(_FLIP @ M if k >= 4 else M)


def dihedral_tensor(img, k):
    """Lật/xoay ảnh. img: tensor (..., cao, rộng)."""
    img = torch.rot90(img, k % 4, dims=(-2, -1))
    return img.flip(-1) if k >= 4 else img


def dihedral_img(img, k):
    """Như trên, cho ảnh numpy (cao, rộng, ...)."""
    img = np.rot90(img, k % 4, axes=(0, 1))
    return np.ascontiguousarray(img[:, ::-1] if k >= 4 else img)


def dihedral_vec(d, k):
    """Lật/xoay độ lệch (dx, dy) cùng kiểu với ảnh."""
    return np.asarray(d, np.float64).reshape(-1, 2) @ DIHEDRAL_M[k].T


def dihedral_vec_inv(d, k):
    """Phép ngược: đưa độ lệch về hướng ảnh gốc."""
    return np.asarray(d, np.float64).reshape(-1, 2) @ DIHEDRAL_M[k]


def dihedral_xy(xy, k, size):
    """Toạ độ mới của điểm (x, y) sau khi lật/xoay ảnh vuông size x size."""
    center = size / 2.0
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    return dihedral_vec(xy - center, k) + center


# ===== 2. CẮT ẢNH QUANH NHÂN =====
# Tâm thường lẻ (x = 100.3) nên cắt 2 bước:
#   chép một cửa sổ hơi rộng theo pixel nguyên -> nội suy đúng vùng cần lấy

PAD = 2    # số pixel chừa thêm mỗi bên


def extract_patches(img, centers, size, fill=0.0, device="cpu"):
    """Cắt ô vuông size x size quanh mỗi tâm.

    Vào: img (cao, rộng, kênh), centers (N, 2), fill = màu cho phần ngoài ảnh
    Ra:  patches (N, kênh, size, size), valid (N, 1, size, size): 1 = trong ảnh
    """
    centers = np.asarray(centers, np.float64).reshape(-1, 2)
    H, W = img.shape[:2]
    img = img.reshape(H, W, -1)
    C, N = img.shape[2], len(centers)
    if N == 0:
        return (torch.zeros(0, C, size, size, device=device),
                torch.zeros(0, 1, size, size, device=device))

    # Bước 1: chép cửa sổ (kênh cuối là "valid")
    win = size + 2 * PAD
    windows = np.zeros((N, win, win, C + 1), np.float32)
    windows[..., :C] = fill
    offsets = []                                       # vị trí ô cần lấy trong cửa sổ

    for n, (cx, cy) in enumerate(centers):
        left, top = cx - size / 2.0, cy - size / 2.0   # mép ô, là số lẻ
        x0 = int(np.floor(left)) - PAD                 # góc cửa sổ, là số nguyên
        y0 = int(np.floor(top)) - PAD
        offsets.append((left - x0, top - y0))

        xa, xb = max(0, x0), min(W, x0 + win)          # phần nằm trong ảnh
        ya, yb = max(0, y0), min(H, y0 + win)
        if xb > xa and yb > ya:
            inside = windows[n, ya - y0:yb - y0, xa - x0:xb - x0]
            inside[..., :C] = img[ya:yb, xa:xb]
            inside[..., C] = 1.0

    # Bước 2: nội suy (grid_sample dùng toạ độ từ -1 đến 1)
    windows = torch.from_numpy(windows).to(device).permute(0, 3, 1, 2)
    offsets = torch.tensor(offsets, dtype=torch.float32, device=device)
    pixel = torch.arange(size, dtype=torch.float32, device=device) + 0.5

    gx = (offsets[:, 0:1] + pixel) / win * 2 - 1
    gy = (offsets[:, 1:2] + pixel) / win * 2 - 1
    grid = torch.stack([gx[:, None, :].expand(N, size, size),
                        gy[:, :, None].expand(N, size, size)], dim=-1)

    out = F.grid_sample(windows, grid, mode="bilinear",
                        padding_mode="zeros", align_corners=False)
    return out[:, :C], out[:, C:]


# ===== 3. IoU HAI KHUNG CÙNG CỠ =====

def iou_fixed(dx, dy, box=100.0):
    """IoU của hai khung có tâm lệch (dx, dy). Dùng được cho numpy và torch."""
    lib = torch if isinstance(dx, torch.Tensor) else np
    overlap_x = lib.clip(box - abs(dx), 0, None)
    overlap_y = lib.clip(box - abs(dy), 0, None)
    inter = overlap_x * overlap_y
    return inter / (2 * box * box - inter)             # giao / hợp


# ===== TỰ KIỂM TRA =====
if __name__ == "__main__":
    # Lật/xoay ảnh phải khớp với lật/xoay độ lệch
    img = torch.zeros(101, 101)
    img[57, 70] = 1                                    # chấm lệch (+20, +7) so với tâm
    for k in range(8):
        y, x = dihedral_tensor(img, k).nonzero()[0].tolist()
        assert np.allclose((x - 50, y - 50), dihedral_vec([20, 7], k)[0]), k
        assert np.allclose(dihedral_vec_inv(dihedral_vec([20, 7], k), k), [20, 7]), k

    # Cắt tại tâm lẻ phải đúng: ảnh thử có giá trị pixel = x + 2y
    yy, xx = np.mgrid[0:200, 0:200].astype(np.float32) + 0.5
    c = np.array([[100.3, 87.75], [55.5, 140.25]])
    patches, _ = extract_patches((xx + 2 * yy)[..., None], c, 8)
    middle = patches[:, 0, 3:5, 3:5].mean((1, 2)).numpy()
    assert np.allclose(middle, c[:, 0] + 2 * c[:, 1], atol=1e-3), middle

    print("geom: OK. IoU khi lệch 2.6 px =", round(float(iou_fixed(2.6, 0.0)), 4))
