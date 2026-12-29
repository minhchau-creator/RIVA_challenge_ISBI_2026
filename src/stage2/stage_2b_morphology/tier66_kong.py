"""Tier66: 66 local stain / texture descriptors around a point (no mask needed).
COPIED VERBATIM from the Center-DETR post-processing of team Yan Kong (RIVA Track A), src/stage1/co-detr/tier66.py — credit them.
Dùng bởi stage_2b_morphology/morphology_formulas.py (tier66_features). xy = image pixel coordinates (geometry)."""
# 66 số mô tả màu và kết cấu quanh một điểm, chép từ code của đội Yan Kong (ghi công); phần comment tiếng Việt là bổ sung.
#
# KÝ HIỆU
#   OD_k = −ln(clip(I_k / 255, 1/255, 1)), k = R, G, B      mật độ quang: càng đậm càng lớn
#   D(r) = {điểm cách tâm ≤ r px}      V(r) = {r < khoảng cách ≤ ⌊1,25 r⌋}, tức vành 6-7, 12-15, 20-25, 32-40 px
#   c = các giá trị H trong D(12) (vùng nhân)      a = các giá trị H trong vành 16-24 px (vùng xung quanh)
#   m_r = trung bình H trong D(r)      G_σ = ảnh H làm mờ Gauss độ rộng σ      TB = trung bình, std = độ lệch chuẩn
#
# 5 BẢN ĐỒ MÀU (color_maps)
#   h       H = clip((0,65 OD_R + 0,704 OD_G + 0,286 OD_B) / 2, 0, 2)      lượng hematoxylin (thuốc nhuộm nhân)
#   dark    1 − (R + G + B) / (3 · 255)                                  độ tối
#   odmean  (OD_R + OD_G + OD_B) / 3                                     mật độ quang trung bình
#   rg      OD_R − OD_G                                                  chênh màu đỏ / lục
#   bg      OD_B − OD_G                                                  chênh màu lam / lục
#
# NHÓM 1, cột 0-39: 5 bản đồ × 4 bán kính (6, 12, 20, 32) × 2 số; bản đồ m, bán kính r
#   {m}_contrast{r} = TB_D(r)(m) − TB_V(r)(m)      trong đậm hơn viền bao nhiêu
#   {m}_std{r}      = std_D(r)(m)                  trong vùng có đồng đều không
#   Cột = 8 · (thứ tự bản đồ) + 2 · (thứ tự bán kính) + (0: contrast, 1: std):
#   h 0-7 | dark 8-15 | odmean 16-23 | rg 24-31 | bg 32-39
# NHÓM 2, cột 40-65: 26 số, công thức ghi cạnh từng tên trong names66 bên dưới
import numpy as np
from scipy.ndimage import gaussian_filter, laplace
h_vector = np.asarray([0.65, 0.704, 0.286], dtype=np.float32)
od_lut = -np.log(np.clip(np.arange(256, dtype=np.float32) / 255, 1 / 255, 1))
fields = ('h', 'dark', 'odmean', 'rg', 'bg')
radii = (6, 12, 20, 32)
names66 = tuple((f'{c}_{stat}{r}' for c in fields for r in radii for stat in ('contrast', 'std'))) + (
    'rel_contrast',          # 40  (TB c − TB a) / (|TB c| + |TB a| + 0,001)      tương phản tương đối
    'local_z',               # 41  (TB c − TB a) / (std a + 0,02)                 tương phản tính theo độ dao động xung quanh
    'mad',                   # 42  TB |c − trung vị c|                            độ phân tán bền
    'iqr',                   # 43  P75(c) − P25(c)                                khoảng tứ phân vị
    'tailwidth',             # 44  P90(c) − P10(c)                                độ rộng phân bố
    'entropy8',              # 45  −Σ p ln p, histogram c 8 ô trên [0, 2]         độ hỗn loạn chất nhiễm sắc
    'entropy16',             # 46  như trên, 16 ô trên [0, 2]
    'entropy_adaptive',      # 47  như trên, 32 ô trên [min c, max c]
    'radial_slope',          # 48  m_6 − m_32                                     độ đậm giảm từ tâm ra ngoài
    'radial_curve',          # 49  m_6 − 2 m_12 + m_20                            độ cong của mức giảm đó
    'structure_coherence',   # 50  √((Jxx − Jyy)² + 4 Jxy²) / (Jxx + Jyy + 1e-6), J = TB tích gradient H trong D(12)   vân có hướng rõ không
    'structure_energy',      # 51  Jxx + Jyy = TB |∇H|² trong D(12)               vân mạnh hay yếu
    'dog2_6',                # 52  (G_2 − G_6) tại tâm                            đốm đậm cỡ nhỏ
    'dog4_12',               # 53  (G_4 − G_12) tại tâm                           đốm đậm cỡ lớn
    'log2',                  # 54  −2² · ∇²G_2 tại tâm                            đốm đậm cỡ nhỏ (Laplace của Gauss)
    'log4',                  # 55  −4² · ∇²G_4 tại tâm                            đốm đậm cỡ lớn
    'mass_offset',           # 56  |μ| / 20, μ = Σ w d / Σ w trong D(20), d = vectơ từ tâm, w = max(H − P20, 0) + 1e-6   khối đậm lệch khỏi tâm
    'mass_anisotropy',       # 57  √((Cxx − Cyy)² + 4 Cxy²) / (Cxx + Cyy + 1e-6), C = hiệp phương sai của d theo w   khối đậm dẹt / dài
    'radial_grad',           # 58  TB (∇H · d / |d|) trong D(20)                  âm = đậm ở tâm, nhạt dần ra ngoài
    'radial_abs',            # 59  TB |∇H · d / |d|| trong D(20)                  độ rõ của biên theo hướng tâm
    'rg_center',             # 60  TB rg trong D(12)                              sắc đỏ / lục của nhân
    'bg_center',             # 61  TB bg trong D(12)                              sắc lam / lục của nhân
    'color_spread',          # 62  √(std(rg)² + std(bg)²) trong D(12)             màu loang lổ hay đều
    'global_z',              # 63  (TB c − TB H cả ảnh) / (std H cả ảnh + 0,02)    đậm hơn mức chung của ảnh bao nhiêu
    'approx_percentile',     # 64  tỉ lệ pixel cả ảnh có H ≤ khoảng TB c (CDF 256 ô)   nhân đậm thứ mấy trong ảnh
    'coverage32'             # 65  tỉ lệ D(32) nằm trong ảnh                      < 1 khi nút sát mép ảnh
)


# Tính 5 bản đồ màu, trả (H, W, 5) theo thứ tự fields: h, dark, odmean, rg, bg.
def color_maps(image):
    od = od_lut[image]
    h = np.clip(od @ h_vector / 2, 0, 2)
    dark = 1 - (image.astype(np.float32) / 255).mean(2, dtype=np.float32)
    return np.stack(
        (h, dark, od.mean(2), od[:, :, 0] - od[:, :, 1], od[:, :, 2] - od[:, :, 1]),
        axis=-1
    )


# Toạ độ (dx, dy) của vùng lo ≤ khoảng cách ≤ hi (strict: lo < khoảng cách ≤ hi).
def support(lo, hi, strict=False):
    y, x = np.mgrid[-hi:hi + 1, -hi:hi + 1]
    d = x * x + y * y
    m = (d > lo * lo if strict else d >= lo * lo) & (d <= hi * hi)
    return (x[m], y[m])


# Lấy giá trị bản đồ m trong vùng quanh từng điểm; valid = False ở pixel rơi ra ngoài ảnh.
def gather(m, xy, region):
    dx, dy = region
    x = xy[:, 0, None] + dx
    y = xy[:, 1, None] + dy
    valid = (x >= 0) & (y >= 0) & (x < m.shape[1]) & (y < m.shape[0])
    z = m[y.clip(0, m.shape[0] - 1), x.clip(0, m.shape[1] - 1)]

    return (z, valid)


# Trung bình và độ lệch chuẩn của vùng, chỉ tính pixel nằm trong ảnh.
def stats(m, xy, region):
    z, v = gather(m, xy, region)
    if z.ndim == 3:
        v = v[..., None]
    count = v.sum(1)
    mean = np.where(v, z, 0).sum(1, dtype=np.float64) / count
    std = np.sqrt(np.where(v, (z - mean[:, None]) ** 2, 0).sum(1) / count)

    return (mean, std)


# Entropy = −Σ p ln p của histogram.
def entropy(z, bins, limits):
    hist = np.histogram(z, bins=bins, range=limits)[0]
    p = hist[hist > 0] / hist.sum()
    return -(p * np.log(p)).sum()


# Tính đủ 66 số: multi = cột 0-39 (nhóm 1), out = cột 40-65 (nhóm 2), cùng thứ tự names66.
def expanded(maps, xy):
    h = maps[:, :, 0]
    gy, gx = np.gradient(h)
    g2, g4 = (gaussian_filter(h, 2), gaussian_filter(h, 4))
    blobs = (
        g2 - gaussian_filter(h, 6),
        g4 - gaussian_filter(h, 12),
        -4 * laplace(g2),
        -16 * laplace(g4)
    )
    glob = (h.mean(), h.std())
    cdf = np.cumsum(np.histogram(h, bins=256, range=(0, 2))[0]) / h.size
    regions = {r: support(0, r) for r in radii}
    rings = {r: support(r, int(1.25 * r), True) for r in radii}
    # cột 0-39: contrast và std của 5 bản đồ ở 4 bán kính
    multi = []

    for r in radii:
        mean, std = stats(maps, xy, regions[r])
        ring, _ = stats(maps, xy, rings[r])
        multi.append(np.stack((mean - ring, std), axis=-1))

    multi = np.stack(multi, axis=2).reshape(len(xy), 40)
    out = []

    for i, (x, y) in enumerate(xy):

        def values(m, r):
            z, v = gather(m, xy[i:i + 1], r)
            return z[0, v[0]]
        c = values(h, regions[12])
        a = values(h, support(16, 24))
        med = np.median(c)
        p10, p25, p75, p90 = np.percentile(c, [10, 25, 75, 90])
        contrast = c.mean() - a.mean()
        rad = [values(h, regions[r]).mean() for r in radii]
        # cột 40-44: rel_contrast, local_z, mad, iqr, tailwidth
        f = [
            contrast / (abs(c.mean()) + abs(a.mean()) + 0.001),
            contrast / (a.std() + 0.02),
            np.mean(abs(c - med)),
            p75 - p25,
            p90 - p10
        ]
        # cột 45-47: entropy8, entropy16, entropy_adaptive
        f += [entropy(
            c,
            b,
            (0, 2) if b != 32 else (float(c.min()), float(c.max()) + 0.0001)
        ) for b in (8, 16, 32)]
        # cột 48-51: radial_slope, radial_curve, structure_coherence, structure_energy
        px, py = (values(gx, regions[12]), values(gy, regions[12]))
        ax, ay, axy = ((px * px).mean(), (py * py).mean(), (px * py).mean())
        f += [
            rad[0] - rad[3],
            rad[0] - 2 * rad[1] + rad[2],
            np.hypot(ax - ay, 2 * axy) / (ax + ay + 1e-06),
            ax + ay
        ]
        # cột 52-55: dog2_6, dog4_12, log2, log4 (đọc tại đúng pixel tâm)
        f += [b[y, x] for b in blobs]
        # cột 56-57: mass_offset, mass_anisotropy
        dx, dy = regions[20]
        _, v = gather(h, xy[i:i + 1], regions[20])
        d = np.column_stack((dx, dy))[v[0]].astype(float)
        z = values(h, regions[20])
        w = np.maximum(z - np.percentile(z, 20), 0) + 1e-06
        mu = (w[:, None] * d).sum(0) / w.sum()
        q = d - mu
        cov = q.T * w @ q / w.sum()
        f += [
            np.linalg.norm(mu) / 20,
            np.hypot(cov[0, 0] - cov[1, 1], 2 * cov[0, 1]) / (np.trace(cov) + 1e-06)
        ]
        # cột 58-65: radial_grad, radial_abs, rg_center, bg_center, color_spread, global_z, approx_percentile, coverage32
        mask = (d * d).sum(1) > 0
        px, py = (values(gx, regions[20])[mask], values(gy, regions[20])[mask])
        proj = (px * d[mask, 0] + py * d[mask, 1]) / np.linalg.norm(d[mask], axis=1)
        rg, bg = (values(maps[:, :, 3], regions[12]), values(maps[:, :, 4], regions[12]))
        _, v32 = gather(h, xy[i:i + 1], regions[32])
        f += [
            proj.mean(),
            abs(proj).mean(),
            rg.mean(),
            bg.mean(),
            np.hypot(rg.std(), bg.std()),
            (c.mean() - glob[0]) / (glob[1] + 0.02),
            cdf[int(np.clip(c.mean() / 2 * 256, 0, 255))],
            v32.mean()
        ]
        out.append(f)

    return np.column_stack((multi, np.asarray(out))).astype(np.float32)


# Làm tròn toạ độ về trong ảnh.
def anchor(image, xy):
    return np.rint(xy).astype(int).clip([0, 0], [image.shape[1] - 1, image.shape[0] - 1])


# Hàm chính: trả đúng 66 số cho mỗi điểm.
def scalar_features(image, xy, keys=(66,)):
    if tuple(keys) != (66,):
        raise ValueError('Only Tier66 is supported')
    if not len(xy):
        return {66: np.empty((0, 66), np.float32)}
    return {66: expanded(color_maps(image), anchor(image, xy))}
