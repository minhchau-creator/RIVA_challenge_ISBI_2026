"""TẦNG 2b · CÁC CÔNG THỨC TÍNH ĐẶC TRƯNG HÌNH THÁI NHÂN ❄ (không học, tính sẵn).  Ba nguồn, đúng như sơ đồ kiến trúc:

  A. Mask CellposeSAM (nhân cả ảnh)  -> 6 số đo của nhân chứa nút + bảng nhân của ảnh (dùng cho mật độ, kích thước, xem in_image_comparison.py)
  B. NuClick tại nút (point prompt)  -> 11 số: diện tích, lệch tâm click, độ ổn định, xác suất, hình dạng, độ đậm, Dice với CellposeSAM
  C. Tier66 (đội Yan Kong)           -> 66 số màu / kết cấu quanh điểm (code chép nguyên ở tier66_kong.py, ghi công)

Toạ độ nút luôn là toạ độ hình học (x, y) của ảnh 1024 × 1024.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, cKDTree

from config import S, NUC_START_PX, WORK

# =============================================================================================
# A. CELLPOSESAM: hình thái nhân chứa nút
# =============================================================================================
CELLPOSE_COLS = ["log_area", "circularity", "solidity", "eccentricity", "log_perimeter", "dist_centroid"]
#   cột  tên             công thức (A = số pixel của nhân, P = chu vi)          ý nghĩa
#   0    log_area        ln A                                                  nhân to hay nhỏ
#   1    circularity     4π A / P², chặn trong [0, 1]                          1 = tròn, càng nhỏ biên càng méo
#   2    solidity        A / diện tích bao lồi                                 1 = biên lồi, nhỏ = biên lõm
#   3    eccentricity    √(1 − (trục ngắn / trục dài)²) của elip tương đương      0 = tròn, gần 1 = dài
#   4    log_perimeter   ln max(P, 1)                                          chu vi
#   5    dist_centroid   khoảng cách nút -> trọng tâm nhân / 10                nút đặt lệch tâm bao nhiêu
#   6    has_mask        1 nếu nút có nhân, 0 nếu không (thêm ở standardize_cellpose)
#   Cột 0-5 sau đó chuẩn hoá z = (x − TB train) / std train.
MORPH_STATS = WORK / "morph_stats.json"          # trung bình / độ lệch chuẩn 6 số đo trên nhân train (morph_stats.py)
NUCLEI_COLUMNS = ["image_filename", "nuc_id", "area", "cy", "cx", "perimeter", "solidity", "eccentricity", "circularity"]


def nuclei_table(image_name, mask):
    """Bảng số đo của MỌI nhân trong mask CellposeSAM của một ảnh (= một ảnh của nuclei.csv).
    circularity = 4π · diện tích / chu vi²  (1 = tròn hoàn hảo)."""
    from skimage.measure import regionprops_table
    if mask.max() == 0:
        return pd.DataFrame(columns=NUCLEI_COLUMNS)
    t = pd.DataFrame(regionprops_table(mask, properties=("label", "area", "centroid", "perimeter", "solidity", "eccentricity")))
    t = t.rename(columns={"label": "nuc_id", "centroid-0": "cy", "centroid-1": "cx"}); t["cx"] += 0.5; t["cy"] += 0.5
    t["circularity"] = (4 * np.pi * t.area / np.maximum(t.perimeter, 1e-6) ** 2).clip(0, 1); t.insert(0, "image_filename", image_name)
    return t


def cellpose_measurements(node_xy, mask, image_nuclei):
    """6 số đo của nhân chứa từng nút.
    Nhân của nút = nhân phủ pixel tại nút; nút rơi ra nền thì lấy nhân có trọng tâm gần nhất nếu cách ≤ NUC_START_PX (10 px).
    Trả (measurements (N, 6), has_mask (N,)); nút không có nhân: 6 số = 0, has_mask = False."""
    n_nodes = len(node_xy)
    measurements = np.zeros((n_nodes, len(CELLPOSE_COLS)), np.float32)
    has_mask = np.zeros(n_nodes, bool)
    if mask is None or image_nuclei is None or len(image_nuclei) == 0 or n_nodes == 0:
        return measurements, has_mask
    nuclei = image_nuclei.set_index("nuc_id")
    centroids = nuclei[["cx", "cy"]].to_numpy()
    pixel_x = np.clip(np.floor(node_xy[:, 0]).astype(int), 0, S - 1)
    pixel_y = np.clip(np.floor(node_xy[:, 1]).astype(int), 0, S - 1)
    nucleus_ids = mask[pixel_y, pixel_x]                                              # mask tra theo [hàng = y, cột = x]
    for i, nucleus_id in enumerate(nucleus_ids):
        node_x, node_y = node_xy[i]
        if not (nucleus_id > 0 and nucleus_id in nuclei.index):                      # nút rơi ra nền: tìm nhân gần nhất
            distances = np.hypot(centroids[:, 0] - node_x, centroids[:, 1] - node_y)
            nearest = int(np.argmin(distances))
            if distances[nearest] > NUC_START_PX:
                continue
            nucleus_id = nuclei.index[nearest]
        nucleus = nuclei.loc[nucleus_id]
        measurements[i] = (np.log(nucleus.area),                                     # log diện tích
                           nucleus.circularity,                                      # độ tròn
                           nucleus.solidity,                                         # độ đặc
                           nucleus.eccentricity,                                     # độ lệch tâm
                           np.log(max(nucleus.perimeter, 1.0)),                      # log chu vi
                           np.hypot(nucleus.cx - node_x, nucleus.cy - node_y) / 10.0)   # khoảng cách nút -> trọng tâm nhân, chia 10
        has_mask[i] = True
    return measurements, has_mask


def standardize_cellpose(measurements, has_mask):
    """z-score theo thống kê train (morph_stats.json) + cờ có mask -> (N, 7). Nút không có nhân: 6 số = 0, cờ = 0."""
    st = json.loads(MORPH_STATS.read_text())
    z = (measurements - np.array(st["mean"], np.float32)) / np.array(st["std"], np.float32)
    z[~has_mask] = 0
    return np.concatenate([z, has_mask[:, None].astype(np.float32)], 1).astype(np.float32)


def log_area_from_standardized(morph):
    """Ngược của standardize_cellpose cho cột 0: log diện tích nhân thật (NaN nếu nút không có nhân)."""
    st = json.loads(MORPH_STATS.read_text())
    log_area = morph[:, 0] * st["std"][0] + st["mean"][0]
    log_area[morph[:, 6] <= 0] = np.nan
    return log_area


# =============================================================================================
# B. NUCLICK: mask nhân theo một click tại nút (MONAI pathology_nuclick_annotation)
# =============================================================================================
NUCLICK_COLS = ["nc_area", "nc_cdist", "nc_stab", "nc_pc", "nc_pm", "nc_ecc", "nc_sol", "nc_circ", "nc_od", "nc_gstd", "nc_cp"]
#   Ký hiệu: P = bản đồ xác suất NuClick; M = {P > 0,5}, chỉ giữ mảng chứa click (không có thì mảng lớn nhất); s = scale = 0,5
#            |M| = số pixel của M; Dice(X, Y) = 2 |X ∩ Y| / (|X| + |Y|)
#   cột  tên       công thức                                                   ý nghĩa
#   0    nc_area   |M| / s²                                                    diện tích nhân (px² ảnh gốc)
#   1    nc_cdist  |trọng tâm M − click| / s                                   click lệch tâm nhân bao nhiêu px
#   2    nc_stab   TB Dice(M, M_j), M_j = mask khi dời click J = 6 px, 4 hướng   click giữa nhân thật -> mask ổn định
#   3    nc_pc     P tại click                                                 chắc chắn có nhân tại nút không
#   4    nc_pm     TB P trong M                                                mask chắc chắn đến đâu
#   5    nc_ecc    √(1 − λ_min / λ_max), λ = trị riêng hiệp phương sai toạ độ    0 = tròn, gần 1 = dài
#   6    nc_sol    min(|M| / diện tích bao lồi, 1)                             nhỏ = biên lõm
#   7    nc_circ   4π |M| / (số pixel biên)²                                   càng nhỏ biên càng méo
#   8    nc_od     TB OD trong M, OD = −ln(clip(I / 255, 1/255, 1)) TB 3 kênh   nhân đậm hay nhạt
#   9    nc_gstd   std mức xám (R + G + B) / 3 trong M                         chất nhiễm sắc thô hay mịn
#   10   nc_cp     Dice(M, nhân CellposeSAM chứa nút); 0 nếu nút ở nền           hai mô hình tách nhân có khớp nhau không
#   Mask rỗng: nc_area = nc_cdist = 0, nc_pc vẫn có, các cột còn lại NaN.
PATCH = 128                                       # cỡ cửa sổ đưa vào NuClick


def load_nuclick(bundle, dev):
    """Mạng NuClick (BasicUNet 5 kênh vào: RGB + click + các nhân khác) từ gói MONAI."""
    from monai.networks.nets import BasicUNet
    paths = sorted(Path(bundle).expanduser().rglob("model.pt"))
    assert paths, f"không thấy model.pt trong {bundle}"
    sd = torch.load(paths[0], map_location="cpu")
    sd = sd["model"] if isinstance(sd, dict) and isinstance(sd.get("model"), dict) else sd
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    net = BasicUNet(spatial_dims=2, in_channels=5, out_channels=1, features=(32, 64, 128, 256, 512, 32))
    net.load_state_dict(sd)
    return net.to(dev).eval()


def nuclick_window(image_t, center, scale):
    """Cửa sổ RGB (3, 128, 128) trong [−1, 1], tâm `center`, thu phóng `scale` (128 / scale px ảnh gốc); trả cả gốc cửa sổ (x0, y0)."""
    H, W = image_t.shape[-2:]; src = PATCH / scale
    x0, y0 = center[0] - src / 2, center[1] - src / 2
    g = (np.arange(PATCH) + 0.5) / scale
    gx, gy = np.meshgrid(x0 + g - 0.5, y0 + g - 0.5)
    grid = torch.from_numpy(np.stack([gx / (W - 1) * 2 - 1, gy / (H - 1) * 2 - 1], -1)[None]).float()
    p = F.grid_sample(image_t, grid, mode="bilinear", padding_mode="border", align_corners=True)[0]
    return p / 127.5 - 1, (x0, y0)


def click_map(points, x0, y0, scale):
    """Ảnh 1 kênh 128 × 128, giá trị 1 tại vị trí các click."""
    m = torch.zeros(1, PATCH, PATCH)
    for q in points:
        u, v = int((q[0] - x0) * scale), int((q[1] - y0) * scale)
        if 0 <= u < PATCH and 0 <= v < PATCH:
            m[0, v, u] = 1.0
    return m


def component_at(mask, u, v):
    """Chỉ giữ thành phần liên thông chứa (u, v); không chứa thì giữ thành phần lớn nhất."""
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    c = lab[v, u] if 0 <= u < PATCH and 0 <= v < PATCH else 0
    if c == 0:
        c = 1 + int(np.argmax(ndi.sum(mask, lab, range(1, n + 1))))
    return lab == c


def mask_shape(mask):
    """(độ lệch tâm, độ đặc, độ tròn) của một mask nhị phân."""
    yy, xx = np.nonzero(mask)
    if len(yy) < 5:
        return np.nan, np.nan, np.nan
    ev = np.sort(np.linalg.eigvalsh(np.cov(np.stack([xx, yy]).astype(float))))
    eccentricity = float(np.sqrt(max(0.0, 1 - ev[0] / max(ev[1], 1e-9))))
    try:
        solidity = len(yy) / max(ConvexHull(np.stack([xx, yy], 1)).volume, 1.0)
    except Exception:
        solidity = np.nan
    perimeter = (mask ^ ndi.binary_erosion(mask)).sum()
    circularity = 4 * np.pi * len(yy) / max(perimeter, 1) ** 2
    return eccentricity, float(min(solidity, 1.0)), float(circularity)


def nuclick_features(net, dev, image, xy, others, scale=0.5, J=6.0, cellpose_mask=None, bs=256, ref=None):
    """11 số NuClick cho mọi nút của MỘT ảnh -> (N, 11).
    image uint8 (H, W, 3); xy (N, 2) nút; others (M, 2) điểm 'nhân khác' (kênh click âm); scale 0.5; J = 6 px (dời click đo độ ổn định).
    ref (N, 2) điểm GT ghép với nút (NaN = không có): thêm cột 12 = Dice(mask click tại nút, mask click tại GT)
        = NHÃN của Confidence head (chỉ tính khi chuẩn bị dữ liệu train)."""
    n_clicks = 5 + (ref is not None)                                                  # click tại nút + 4 click dời (+ click tại GT)
    image_t = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1)[None].float()
    tree = cKDTree(others) if len(others) else None
    shifts = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], float) * J
    X, meta = [], []
    for i, c in enumerate(xy):
        window, (x0, y0) = nuclick_window(image_t, c, scale)
        near = others[[k for k in tree.query_ball_point(c, PATCH / scale) if np.hypot(*(others[k] - c)) > 10]] if tree is not None else np.zeros((0, 2))
        negative = click_map(near, x0, y0, scale)
        clicks = [c + d for d in [np.zeros(2)] + list(shifts)]                        # cùng cửa sổ, chỉ dời click -> mask cùng toạ độ
        if ref is not None:
            clicks.append(ref[i] if np.isfinite(ref[i]).all() else c)
        for q in clicks:
            X.append(torch.cat([window, click_map([q], x0, y0, scale), negative], 0)); meta.append((i, x0, y0))
    prob = []
    with torch.no_grad():
        for k in range(0, len(X), bs):
            prob.append(torch.sigmoid(net(torch.stack(X[k:k + bs]).to(dev)))[:, 0].cpu().numpy())
    prob = np.concatenate(prob) if prob else np.zeros((0, PATCH, PATCH))
    gray = image.astype(np.float32).mean(2)
    optical_density = -np.log(np.clip(image.astype(np.float32) / 255.0, 1 / 255, 1)).mean(2)
    out = np.full((len(xy), 11 + (ref is not None)), np.nan, np.float32); u0 = v0 = PATCH // 2
    for i, c in enumerate(xy):
        P = prob[n_clicks * i:n_clicks * i + n_clicks]; x0, y0 = meta[n_clicks * i][1:]
        if ref is not None and np.isfinite(ref[i]).all():                            # nhãn Confidence = Dice(mask tại nút, mask tại GT)
            ur, vr = int((ref[i][0] - x0) * scale), int((ref[i][1] - y0) * scale)
            m0, mr = component_at(P[0] > 0.5, u0, v0), component_at(P[5] > 0.5, ur, vr)
            if not (0 <= ur < PATCH and 0 <= vr < PATCH):
                mr = np.zeros_like(m0)
            out[i, 11] = 2 * (m0 & mr).sum() / (m0.sum() + mr.sum()) if (m0.sum() + mr.sum()) else 0.0
        masks = [component_at(P[0] > 0.5, u0, v0)]
        for j, d in enumerate(shifts):
            masks.append(component_at(P[j + 1] > 0.5, int(u0 + d[0] * scale), int(v0 + d[1] * scale)))
        m = masks[0]; area = m.sum()
        if area == 0:
            out[i, :2] = 0.0; out[i, 3] = float(P[0][v0, u0]); continue
        dice_shift = [2 * (m & mm).sum() / (area + mm.sum()) if (area + mm.sum()) else 0.0 for mm in masks[1:]]
        yy, xx = np.nonzero(m)
        fy = np.clip((y0 + (yy + 0.5) / scale).astype(int), 0, image.shape[0] - 1)   # pixel mask -> pixel ảnh gốc
        fx = np.clip((x0 + (xx + 0.5) / scale).astype(int), 0, image.shape[1] - 1)
        center_dist = np.hypot(xx.mean() - u0, yy.mean() - v0) / scale
        eccentricity, solidity, circularity = mask_shape(m)
        dice_cellpose = np.nan
        if cellpose_mask is not None:
            lid = cellpose_mask[min(max(int(c[1]), 0), cellpose_mask.shape[0] - 1), min(max(int(c[0]), 0), cellpose_mask.shape[1] - 1)]
            if lid:
                inst = cellpose_mask == lid; inter = inst[fy, fx].sum() / scale ** 2
                dice_cellpose = 2 * inter / (area / scale ** 2 + inst.sum())           # 1 pixel cửa sổ = 1/scale² pixel gốc
            else:
                dice_cellpose = 0.0
        out[i, :11] = [area / scale ** 2, center_dist, float(np.mean(dice_shift)), float(P[0][v0, u0]), float(P[0][m].mean()),
                       eccentricity, solidity, circularity, float(optical_density[fy, fx].mean()), float(gray[fy, fx].std()), dice_cellpose]
    return out


# =============================================================================================
# C. TIER66 (đội Yan Kong): 66 số màu / kết cấu quanh điểm, không cần mask
#   cột 0-39   {h, dark, odmean, rg, bg} × bán kính {6, 12, 20, 32} × {contrast = TB trong − TB vành ngoài, std}
#   cột 40-47  tương phản và phân bố độ đậm: rel_contrast, local_z, mad, iqr, tailwidth, entropy8, entropy16, entropy_adaptive
#   cột 48-59  cấu trúc: radial_slope, radial_curve, structure_coherence, structure_energy, dog2_6, dog4_12, log2, log4,
#              mass_offset, mass_anisotropy, radial_grad, radial_abs
#   cột 60-65  màu và vị trí so với cả ảnh: rg_center, bg_center, color_spread, global_z, approx_percentile, coverage32
#   Công thức từng cột: xem names66 trong tier66_kong.py
# =============================================================================================
def tier66_features(image, xy):
    """(N, 66); giá trị NaN / vô cực -> 0."""
    from stage2.stage_2b_morphology.tier66_kong import scalar_features
    return np.nan_to_num(scalar_features(image, xy)[66], nan=0, posinf=0, neginf=0).astype(np.float32)
