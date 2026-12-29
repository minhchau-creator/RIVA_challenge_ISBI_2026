"""TẦNG 2b · SO TRONG CÙNG ẢNH  (hộp "So trong cùng ảnh: x − trung vị ảnh, hạng %" của sơ đồ kiến trúc).

Crop 224 không cho biết thang đo của cả ảnh (ảnh nhuộm đậm / nhạt, nhân to / nhỏ). Vì vậy mỗi số đo của một nút
được so với các nút khác TRONG CÙNG ẢNH, trọng số w = p_tb (nút giống nền ít ảnh hưởng):
  rel_in_image          d = x − trung vị có trọng số của ảnh ;  hạng % có trọng số trong ảnh          -> nhánh M (154 = 77 + 77)
  nucleus_context       A (5): log diện tích nhân − log trung vị nhân cả ảnh, log trung vị đó,
                        số nhân CellposeSAM trong 50 / 100 px, số nút khác trong 100 px                 -> nhánh R
  image_relative        z_PCA − TB ảnh (64) ,  log p v5 − TB ảnh (9)                                     -> nhánh R
  image_means_from_buffer   TB ảnh đọc từ bộ đệm khi train đầu-cuối (mỗi batch chỉ 8 crop có gradient)
  robust_standardize    chuẩn hoá bền (trung vị / IQR của train), NaN -> 0, chặn ±5
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from config import WORK
from stage2.data_preparation.prediction_files import BG, softmax


def cell_weights(B):
    """w = p_tb = Σ_c p(c, tb) từ log p 9 lớp B, chặn dưới 1e-3."""
    return np.clip(softmax(B)[:, :BG].sum(1), 1e-3, None)


# ---------------------------------------------------------------------------------------------
# 1. x − trung vị ảnh và hạng phần trăm trong ảnh
# ---------------------------------------------------------------------------------------------
def rel_in_image(nodes, X, w):
    """nodes: bảng nút (cột image_filename); X (N, k) số đo; w (N,) trọng số.
    Trả d = x − trung vị có trọng số của ảnh, q = hạng phần trăm có trọng số (0..1). Ô NaN giữ NaN; ảnh < 2 giá trị -> NaN."""
    d = np.full_like(X, np.nan); q = np.full_like(X, np.nan)
    for _, rows in nodes.groupby("image_filename", sort=False).indices.items():
        ww = w[rows]
        for j in range(X.shape[1]):
            x = X[rows, j]; ok = np.isfinite(x)
            if ok.sum() < 2:
                continue
            xs, ws = x[ok], ww[ok]
            order = np.argsort(xs, kind="stable"); cum = np.cumsum(ws[order]); total = cum[-1]
            median = xs[order][min(np.searchsorted(cum, 0.5 * total), len(xs) - 1)]
            d[rows[ok], j] = xs - median
            rank = np.empty(len(xs)); rank[order] = (cum - 0.5 * ws[order]) / total
            q[rows[ok], j] = rank
    return d.astype(np.float32), q.astype(np.float32)


# ---------------------------------------------------------------------------------------------
# 2. Chuẩn hoá bền
# ---------------------------------------------------------------------------------------------
def robust_standardize(X, stats=None):
    """(X − trung vị) / IQR theo thống kê train; stats = None -> tính từ X (lúc train). NaN / vô cực -> 0, chặn ±5.
    Trả (X đã chuẩn hoá, stats = (trung vị, IQR))."""
    if stats is None:
        median = np.nanmedian(X, 0)
        iqr = np.nanpercentile(X, 75, 0) - np.nanpercentile(X, 25, 0)
        stats = (median, np.where(iqr > 1e-6, iqr, 1.0))
    Z = np.nan_to_num((X - stats[0]) / stats[1], nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(Z, -5, 5).astype(np.float32), stats


# ---------------------------------------------------------------------------------------------
# 3. A: kích thước và mật độ nhân so với cả ảnh (mask CellposeSAM của mọi nhân trong ảnh)
# ---------------------------------------------------------------------------------------------
def nucleus_context_one_image(xy, log_area, image_nuclei):
    """Một ảnh. xy (n, 2) nút; log_area (n,) log diện tích nhân của nút (NaN = không có); image_nuclei: bảng nhân (cx, cy, area).
    -> (n, 5) = [log diện tích − log trung vị ảnh, log trung vị ảnh, số nhân trong 50 px, số nhân trong 100 px, số nút khác trong 100 px]."""
    out = np.full((len(xy), 5), np.nan, np.float32)
    out[:, 4] = [len(v) - 1 for v in cKDTree(xy).query_ball_point(xy, 100)]
    if image_nuclei is None or len(image_nuclei) == 0:
        return out
    median = float(np.log(image_nuclei.area.median()))
    tree = cKDTree(image_nuclei[["cx", "cy"]].to_numpy())
    out[:, 0] = log_area - median; out[:, 1] = median
    out[:, 2] = [len(v) for v in tree.query_ball_point(xy, 50)]
    out[:, 3] = [len(v) for v in tree.query_ball_point(xy, 100)]
    return out


def nucleus_context(nodes, log_area, nuclei=None):
    """Mọi ảnh của bảng nodes. nuclei = None -> đọc <WORK>/nuclei.csv (bảng nhân CellposeSAM tính sẵn)."""
    if nuclei is None:
        nuclei = pd.read_csv(WORK / "nuclei.csv", usecols=["image_filename", "cx", "cy", "area"])
        nuclei = nuclei[nuclei.image_filename.isin(set(nodes.image_filename))]
    nuclei_of = dict(tuple(nuclei.groupby("image_filename")))
    xy = nodes[["x", "y"]].to_numpy(float)
    out = np.full((len(nodes), 5), np.nan, np.float32)
    for name, rows in nodes.groupby("image_filename", sort=False).indices.items():
        out[rows] = nucleus_context_one_image(xy[rows], log_area[rows], nuclei_of.get(name))
    return out


# ---------------------------------------------------------------------------------------------
# 4. z_PCA và log p của v5 trừ trung bình ảnh
# ---------------------------------------------------------------------------------------------
def image_relative(nodes, B, Zp):
    """B (N, 9) log p 9 lớp v5; Zp (N, 64) z sau PCA. -> (N, 64 + 9) = [z_P − TB_w ảnh | clip(B, −12, 0) − TB_w ảnh]."""
    w = cell_weights(B); L = np.clip(B, -12, 0)
    R = np.zeros((len(nodes), Zp.shape[1] + B.shape[1]), np.float32)
    for _, rows in nodes.groupby("image_filename", sort=False).indices.items():
        ww = w[rows] / w[rows].sum()
        R[rows, :Zp.shape[1]] = Zp[rows] - ww @ Zp[rows]
        R[rows, Zp.shape[1]:] = L[rows] - ww @ L[rows]
    return R


def image_means_from_buffer(B_buffer, Z_buffer, rows_of_image, image_ids):
    """Khi train đầu-cuối: TB ảnh của z_P và clip(B, −12, 0) cho từng nút trong batch, đọc từ BỘ ĐỆM mọi nút train (không gradient).
    rows_of_image: mã ảnh -> các dòng bộ đệm; image_ids: mã ảnh của từng nút trong batch."""
    mean_z = np.zeros((len(image_ids), Z_buffer.shape[1]), np.float32)
    mean_L = np.zeros((len(image_ids), B_buffer.shape[1]), np.float32)
    for g in np.unique(image_ids):
        rows = rows_of_image[g]
        w = np.clip(np.exp(B_buffer[rows])[:, :BG].sum(1), 1e-3, None); w = w / w.sum()
        in_batch = image_ids == g
        mean_z[in_batch] = w @ Z_buffer[rows]
        mean_L[in_batch] = w @ np.clip(B_buffer[rows], -12, 0)
    return mean_z, mean_L
