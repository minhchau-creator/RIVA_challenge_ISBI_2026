"""ĐỌC FILE DỰ ĐOÁN pred_<tên>.csv (do tầng 2a ghi) VÀ CÁC PHÉP ĐỔI XÁC SUẤT DÙNG CHUNG.

Một file pred_<tên>.csv có mỗi dòng là một detection:
  node_id, image_filename, split, x, y, det_score, source_gt, y_label, ord, plab, fold, logit_0 .. logit_7
  plab      = p_tb = xác suất "là tế bào" (= 1 − p_nền của head v5)
  logit_c   = log p(lớp c | là tế bào)
"""
import numpy as np

from config import WORK, CLASSES

N_CLS = len(CLASSES)          # 8 lớp Bethesda
BG = N_CLS                    # chỉ số cột "nền" trong xác suất 9 lớp
PRED_DIR = WORK / "stage4"
LOGIT_COLS = [f"logit_{c}" for c in range(N_CLS)]


def node_dir(save):
    """Thư mục nút của một lần chạy: <WORK>/t76/<save> (keepers.csv, members.csv, morph.npy, t66.npy, nc.npy, nc_tgt.npy)."""
    return WORK / "t76" / save


def load_pred(name, splits):
    """Đọc pred_<name>.csv, chỉ giữ các split cần và bỏ điểm GT thêm vào (source_gt)."""
    import pandas as pd
    d = pd.read_csv(PRED_DIR / f"pred_{name}.csv")
    return d[d.split.isin(splits) & ~d.source_gt.astype(bool)].reset_index(drop=True)


def aligned(name, nodes, splits):
    """Dòng của pred_<name>.csv theo đúng thứ tự node_id của bảng nodes."""
    d = load_pred(name, splits).set_index("node_id")
    return d.loc[nodes.node_id.to_numpy()].reset_index()


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def norm_logp(d):
    """log p(c | tb) chuẩn hoá lại (log-softmax của 8 cột logit_c)."""
    L = d[LOGIT_COLS].to_numpy(np.float32)
    return L - np.log(np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True)) - L.max(1, keepdims=True)


def joint_logp(d):
    """log p chung 9 lớp: [log p(c | tb) + log p_tb  (8 cột) | log (1 − p_tb)  (cột nền)]."""
    pt = np.clip(d.plab.to_numpy(np.float32), 1e-6, 1 - 1e-6)
    return np.concatenate([norm_logp(d) + np.log(pt)[:, None], np.log1p(-pt)[:, None]], 1).astype(np.float32)


def conf_of(d):
    """[logit p_tb, logit det_score] của từng dòng."""
    return np.stack([logit(d.plab.to_numpy(np.float32)), logit(d.det_score.to_numpy(np.float32))], 1).astype(np.float32)
