"""BLOCK 1 — Tiền xử lý: StainNet RIVA + 8 biến thể flip/xoay (nhóm đối xứng của hình vuông).

Chạy thử:  python src/s01_preprocess.py --image LSIL_45_3.png
Kết quả:   outputs/pipeline_ver1/s01_preprocess/*.png  (ảnh raw / StainNet / 8 biến thể)
"""
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import STAINNET_CKPT, OUT, load_image


# ---------------- StainNet (3 lớp conv 1x1, đổi màu từng pixel) ----------------
class StainNet(nn.Module):
    def __init__(self, n_channel=32):
        super().__init__()
        self.rgb_trans = nn.Sequential(
            nn.Conv2d(3, n_channel, 1), nn.ReLU(True),
            nn.Conv2d(n_channel, n_channel, 1), nn.ReLU(True),
            nn.Conv2d(n_channel, 3, 1))

    def forward(self, x):
        return self.rgb_trans(x)


_NET = None


def stainnet_normalize(img):
    """img uint8 (H, W, 3) -> uint8 (H, W, 3) sau khi đổi màu bằng StainNet RIVA."""
    global _NET
    if _NET is None:
        _NET = StainNet()
        _NET.load_state_dict(torch.load(STAINNET_CKPT, map_location="cpu"))
        _NET.eval()
    with torch.no_grad():
        x = torch.from_numpy(img).float().permute(2, 0, 1)[None] / 255
        y = (_NET((x - 0.5) / 0.5) * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).numpy()
    return (y * 255).astype(np.uint8)


# ---------------- 8 biến thể: k = 0..7 ----------------
# k % 4 = số lần xoay 90° ngược chiều kim đồng hồ; k >= 4 thì lật ngang thêm (sau khi xoay)
def dihedral_img(img, k):
    out = np.rot90(img, k % 4)
    if k >= 4:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


def dihedral_xy(xy, k, size=1024):
    """Biến đổi toạ độ (x, y) tương ứng với dihedral_img (ảnh vuông size x size, toạ độ liên tục)."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2).copy()
    for _ in range(k % 4):                       # xoay 90° ngược chiều kim đồng hồ: (x, y) -> (y, size - x)
        xy = np.stack([xy[:, 1], size - xy[:, 0]], axis=1)
    if k >= 4:                                   # lật ngang: x -> size - x
        xy[:, 0] = size - xy[:, 0]
    return xy


def dihedral_dir(d, k):
    """Biến đổi vector hướng (dx, dy) (không có phần tịnh tiến) tương ứng với biến thể k."""
    d = np.asarray(d, dtype=np.float64).reshape(-1, 2).copy()
    for _ in range(k % 4):
        d = np.stack([d[:, 1], -d[:, 0]], axis=1)
    if k >= 4:
        d[:, 0] = -d[:, 0]
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="LSIL_45_3.png")
    a = ap.parse_args()

    img = load_image(a.image)
    norm = stainnet_normalize(img)

    # kiểm tra: pixel đánh dấu ở (x, y) phải nằm đúng chỗ sau khi biến đổi
    S = img.shape[0]
    test = np.zeros((S, S), np.uint8)
    px, py = 200, 700
    test[py, px] = 255
    for k in range(8):
        t = dihedral_img(test[..., None], k)[..., 0]
        ys, xs = np.nonzero(t)
        x2, y2 = dihedral_xy([[px + 0.5, py + 0.5]], k, S)[0]
        assert abs(xs[0] + 0.5 - x2) < 1e-6 and abs(ys[0] + 0.5 - y2) < 1e-6, f"toạ độ sai ở biến thể {k}"
    print("Kiểm tra dihedral_img và dihedral_xy: khớp ở cả 8 biến thể.")

    d = OUT / "s01_preprocess"
    d.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    ax[0].imshow(img); ax[0].set_title("raw"); ax[1].imshow(norm); ax[1].set_title("StainNet RIVA")
    for a_ in ax: a_.axis("off")
    plt.tight_layout(); plt.savefig(d / "raw_vs_stainnet.png", dpi=90); plt.close()

    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    for k, a_ in enumerate(ax.ravel()):
        a_.imshow(dihedral_img(norm, k)); a_.set_title(f"biến thể {k}"); a_.axis("off")
    plt.tight_layout(); plt.savefig(d / "8_variants.png", dpi=70); plt.close()
    print("Đã lưu hình vào", d)
