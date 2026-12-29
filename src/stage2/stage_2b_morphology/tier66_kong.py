"""Tier66: 66 local stain / texture descriptors around a point (no mask needed).
COPIED VERBATIM from the Center-DETR post-processing of team Yan Kong (RIVA Track A), src/experiments/tier66.py — credit them.
Dùng bởi stage_2b_morphology/morphology_formulas.py (tier66_features). xy = image pixel coordinates (geometry)."""
# 66 số mô tả màu và kết cấu quanh một điểm, chép từ code của đội Yan Kong (ghi công).
import numpy as np
from scipy.ndimage import gaussian_filter, laplace
h_vector = np.asarray([0.65, 0.704, 0.286], dtype=np.float32)
od_lut = -np.log(np.clip(np.arange(256, dtype=np.float32) / 255, 1 / 255, 1))
fields = ('h', 'dark', 'odmean', 'rg', 'bg')
radii = (6, 12, 20, 32)
names66 = tuple((f'{c}_{stat}{r}' for c in fields for r in radii for stat in ('contrast', 'std'))) + (
    'rel_contrast',
    'local_z',
    'mad',
    'iqr',
    'tailwidth',
    'entropy8',
    'entropy16',
    'entropy_adaptive',
    'radial_slope',
    'radial_curve',
    'structure_coherence',
    'structure_energy',
    'dog2_6',
    'dog4_12',
    'log2',
    'log4',
    'mass_offset',
    'mass_anisotropy',
    'radial_grad',
    'radial_abs',
    'rg_center',
    'bg_center',
    'color_spread',
    'global_z',
    'approx_percentile',
    'coverage32'
)


# Tính các bản đồ màu.
def color_maps(image):
    od = od_lut[image]
    h = np.clip(od @ h_vector / 2, 0, 2)
    dark = 1 - (image.astype(np.float32) / 255).mean(2, dtype=np.float32)
    return np.stack(
        (h, dark, od.mean(2), od[:, :, 0] - od[:, :, 1], od[:, :, 2] - od[:, :, 1]),
        axis=-1
    )


# Danh sách toạ độ trong vùng tròn.
def support(lo, hi, strict=False):
    y, x = np.mgrid[-hi:hi + 1, -hi:hi + 1]
    d = x * x + y * y
    m = (d > lo * lo if strict else d >= lo * lo) & (d <= hi * hi)
    return (x[m], y[m])


# Lấy giá trị trong vùng.
def gather(m, xy, region):
    dx, dy = region
    x = xy[:, 0, None] + dx
    y = xy[:, 1, None] + dy
    valid = (x >= 0) & (y >= 0) & (x < m.shape[1]) & (y < m.shape[0])
    z = m[y.clip(0, m.shape[0] - 1), x.clip(0, m.shape[1] - 1)]

    return (z, valid)


# Trung bình, độ lệch chuẩn... của vùng.
def stats(m, xy, region):
    z, v = gather(m, xy, region)
    if z.ndim == 3:
        v = v[..., None]
    count = v.sum(1)
    mean = np.where(v, z, 0).sum(1, dtype=np.float64) / count
    std = np.sqrt(np.where(v, (z - mean[:, None]) ** 2, 0).sum(1) / count)

    return (mean, std)


# Độ hỗn loạn của vùng.
def entropy(z, bins, limits):
    hist = np.histogram(z, bins=bins, range=limits)[0]
    p = hist[hist > 0] / hist.sum()
    return -(p * np.log(p)).sum()


# Các đặc trưng mở rộng.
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
        f = [
            contrast / (abs(c.mean()) + abs(a.mean()) + 0.001),
            contrast / (a.std() + 0.02),
            np.mean(abs(c - med)),
            p75 - p25,
            p90 - p10
        ]
        f += [entropy(
            c,
            b,
            (0, 2) if b != 32 else (float(c.min()), float(c.max()) + 0.0001)
        ) for b in (8, 16, 32)]
        px, py = (values(gx, regions[12]), values(gy, regions[12]))
        ax, ay, axy = ((px * px).mean(), (py * py).mean(), (px * py).mean())
        f += [
            rad[0] - rad[3],
            rad[0] - 2 * rad[1] + rad[2],
            np.hypot(ax - ay, 2 * axy) / (ax + ay + 1e-06),
            ax + ay
        ]
        f += [b[y, x] for b in blobs]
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
