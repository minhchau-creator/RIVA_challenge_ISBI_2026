"""Hình học dùng chung (toạ độ HÌNH HỌC, xem config.py): crop dưới pixel, 8 biến thể lật/xoay, IoU box cố định.
Kiểm tra:  python src/riva_pipeline_3/geom.py   (tự kiểm tra crop + lật/xoay bằng số)
"""
import numpy as np
import torch
import torch.nn.functional as F

# ---------------- 8 biến thể (nhóm đối xứng của hình vuông) ----------------
# k % 4 = số lần xoay 90° ngược chiều kim đồng hồ (như np.rot90 / torch.rot90 trên trục (hàng, cột)); k >= 4: lật ngang thêm sau khi xoay.
_ROT = np.array([[0.0, 1.0], [-1.0, 0.0]])          # vector (dx, dy) -> (dy, -dx) khi xoay 90° ngược chiều kim đồng hồ
_FLIP = np.array([[-1.0, 0.0], [0.0, 1.0]])         # lật ngang: dx -> -dx
DIHEDRAL_M = [np.linalg.matrix_power(_ROT, k % 4) if k < 4 else _FLIP @ np.linalg.matrix_power(_ROT, k % 4) for k in range(8)]


def dihedral_vec(d, k):
    """Biến đổi vector (dx, dy) (N, 2) theo biến thể k."""
    return np.asarray(d, np.float64).reshape(-1, 2) @ DIHEDRAL_M[k].T


def dihedral_vec_inv(d, k):
    """Nghịch đảo của dihedral_vec (ma trận trực giao -> chuyển vị)."""
    return np.asarray(d, np.float64).reshape(-1, 2) @ DIHEDRAL_M[k]


def dihedral_xy(xy, k, size):
    """Điểm (x, y) toạ độ hình học của ảnh vuông size x size -> toạ độ sau biến thể k (khớp dihedral_img/dihedral_tensor)."""
    c = size / 2.0
    return dihedral_vec(np.asarray(xy, np.float64).reshape(-1, 2) - c, k) + c


def dihedral_tensor(t, k):
    """t: (..., H, W) tensor -> biến thể k (cùng quy ước với dihedral_xy)."""
    t = torch.rot90(t, k % 4, dims=(-2, -1))
    return t.flip(-1) if k >= 4 else t


def dihedral_img(img, k):
    """img: numpy (H, W, ...) -> biến thể k."""
    out = np.rot90(img, k % 4, axes=(0, 1))
    return np.ascontiguousarray(out[:, ::-1] if k >= 4 else out)


# ---------------- crop dưới pixel ----------------
def extract_patches(img, centers, size, fill=0.0, device="cpu"):
    """Cắt crop size x size có tâm ĐÚNG tại toạ độ hình học thực (không làm tròn), nội suy song tuyến.
    img: numpy (H, W, C) (uint8 hoặc float). centers: (N, 2) (x, y) toạ độ hình học.
    Pixel j của crop có tâm tại  c - size/2 + j + 0.5  trong ảnh. Phần ngoài ảnh = fill.
    Trả: patches float32 tensor (N, C, size, size) (giá trị gốc, chưa chia 255), valid (N, 1, size, size) trong [0, 1]."""
    centers = np.asarray(centers, np.float64).reshape(-1, 2)
    H, W = img.shape[:2]
    C = 1 if img.ndim == 2 else img.shape[2]
    if len(centers) == 0:
        return torch.zeros(0, C, size, size, device=device), torch.zeros(0, 1, size, size, device=device)
    m = 2                                                                    # lề để nội suy
    win = size + 2 * m
    wins, offs = [], []
    src = img.reshape(H, W, C)
    for cx, cy in centers:
        x0 = int(np.floor(cx - size / 2.0)) - m                                 # pixel đầu của cửa sổ nguyên
        y0 = int(np.floor(cy - size / 2.0)) - m
        w = np.full((win, win, C + 1), 0, np.float32)
        w[..., :C] = fill
        sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + win), min(H, y0 + win)
        if sx1 > sx0 and sy1 > sy0:
            w[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0, :C] = src[sy0:sy1, sx0:sx1]
            w[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0, C] = 1.0
        wins.append(w); offs.append((cx - size / 2.0 - x0, cy - size / 2.0 - y0))   # góc trái-trên của crop trong cửa sổ (liên tục)
    t = torch.from_numpy(np.stack(wins)).to(device).permute(0, 3, 1, 2)       # (N, C+1, win, win)
    offs = torch.tensor(offs, dtype=torch.float32, device=device)
    j = torch.arange(size, dtype=torch.float32, device=device) + 0.5            # tâm pixel crop (liên tục, trong crop)
    gx = (offs[:, 0:1] + j[None]) / win * 2 - 1                                 # align_corners=False: toạ độ liên tục u -> u/win*2-1
    gy = (offs[:, 1:2] + j[None]) / win * 2 - 1
    grid = torch.stack(torch.broadcast_tensors(gx[:, None, :], gy[:, :, None]), dim=-1)   # (N, size, size, 2) = (x, y)
    out = F.grid_sample(t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out[:, :C], out[:, C:]


# ---------------- IoU box cố định ----------------
def iou_fixed(dx, dy, box=100.0):
    """IoU giữa 2 box box x box lệch tâm (dx, dy). Chạy được cho numpy và torch (khả vi)."""
    lib = torch if isinstance(dx, torch.Tensor) else np
    ix = lib.clip(box - lib.abs(dx), 0, None) if lib is np else torch.clamp(box - dx.abs(), min=0)
    iy = lib.clip(box - lib.abs(dy), 0, None) if lib is np else torch.clamp(box - dy.abs(), min=0)
    inter = ix * iy
    return inter / (2 * box * box - inter)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # 1) lật/xoay ảnh khớp toạ độ: chấm 1 pixel, biến đổi, so vị trí
    S = 64
    img = np.zeros((S, S), np.float32); i, j = 41, 13; img[j, i] = 1
    for k in range(8):
        jj, ii = np.argwhere(dihedral_img(img, k))[0]
        assert np.allclose(dihedral_xy([i + 0.5, j + 0.5], k, S)[0], (ii + 0.5, jj + 0.5)), k
        t = dihedral_tensor(torch.from_numpy(img), k).numpy()
        assert np.array_equal(t, dihedral_img(img, k)), k
        v = rng.normal(size=(5, 2)); assert np.allclose(dihedral_vec_inv(dihedral_vec(v, k), k), v)
    # 2) crop dưới pixel: ảnh tuyến tính f = x + 2y -> giá trị tâm crop phải đúng bằng f(tâm)
    yy, xx = np.mgrid[0:200, 0:200].astype(np.float32) + 0.5
    lin = (xx + 2 * yy)[..., None]
    c = np.array([[100.3, 87.75], [55.5, 140.25]])
    p, v = extract_patches(lin, c, 8)
    centre = p[:, 0, 3:5, 3:5].mean((1, 2)).numpy()                            # trung bình 4 pixel quanh tâm crop = f(tâm)
    assert np.allclose(centre, c[:, 0] + 2 * c[:, 1], atol=1e-3), centre
    # 3) xoay crop quanh tâm crop: vector lệch biến đổi đúng theo dihedral_vec
    img = np.zeros((101, 101), np.float32); img[50 + 7, 50 + 20] = 1         # chấm lệch (+20, +7) so với tâm crop
    crop = torch.from_numpy(img)
    for k in range(8):
        jj, ii = np.argwhere(dihedral_tensor(crop, k).numpy())[0]
        assert np.allclose((ii - 50, jj - 50), dihedral_vec([20, 7], k)[0]), k
    print("geom: crop dưới pixel + 8 biến thể lật/xoay khớp. IoU lệch (2.6, 0) =", round(float(iou_fixed(2.6, 0.0)), 4))
