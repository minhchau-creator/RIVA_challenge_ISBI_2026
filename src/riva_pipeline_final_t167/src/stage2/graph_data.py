"""TẦNG 4 · dữ liệu đồ thị dùng chung: đọc vector nút (t33), chỉ số đánh giá, ghi file dự đoán cho tầng 5.
Vector đầu vào của nút = [CLS ‖ hình thái ‖ xác suất tầng 3 ‖ điểm thứ bậc ‖ log det_score].
(GT bị sót được thêm vào khi train có det_score = 0 -> dùng 1 cho đặc trưng / trọng số ngữ cảnh.)
"""
# THƯ VIỆN (dữ liệu đồ thị của bản cũ; bản cuối chỉ mượn thư mục ghi dự đoán)
import os

import numpy as np
import pandas as pd

from config import WORK, NILM_ID, NILM_KEEP, CLASSES

N_CLS = len(CLASSES)
NF_DIR = WORK / os.environ.get("RIVA3_NF", "node_feats")             # đổi bằng RIVA3_NF (ví dụ node_feats9 cho tầng 3 có lớp 'không nhãn')
PRED_DIR = WORK / "stage4"


# Nạp dữ liệu từng ảnh.
def load_graphs(splits=None):
    """-> list dict cho từng ảnh (numpy)."""
    gs = []
    for p in sorted(NF_DIR.glob("*.npz")):
        z = np.load(p)
        if splits and str(z["split"]) not in splits:
            continue
        det = np.where(z["source_gt"], 1.0, z["det_score"]).astype(np.float32)
        gs.append(dict(name=p.name[:-4], split=str(z["split"]), fold=int(z["fold"]), node_id=z["node_id"], xy=z["xy"],
                       det=det, det_raw=z["det_score"], y=z["y_label"], source_gt=z["source_gt"], variants=z["variants"],
                       cls=z["cls"], morph=z["morph"], logit=z["logit"], ord=z["ord"],
                       plab=z["plab"] if "plab" in z.files else np.ones(z["ord"].shape, np.float32),
                       plora=z["plora"].astype(np.float32) if "plora" in z.files else None))
    return gs


# Vector đầu vào của mỗi nút.
def node_input(g, v, use_cls=True, use_lora=True):
    """Vector nút của biến thể v (chỉ số trong mảng variants): (N, [D] + M + 8 + 1 + 1 + [8]) float32.
    use_cls=False: bỏ CLS UNI2-h; use_lora: thêm xác suất UNI2-h LoRA (t56) nếu có."""
    p = np.exp(g["logit"][:, v]); p /= p.sum(1, keepdims=True)
    parts = [g["cls"][:, v].astype(np.float32)] if use_cls else []
    tail = [g["plora"]] if use_lora and g.get("plora") is not None else []
    return np.concatenate(parts + [g["morph"], p, g["ord"][:, v, None], np.log(np.clip(g["det"], 1e-3, 1))[:, None],
                                   np.log(np.clip(g["plab"][:, v], 1e-4, 1))[:, None]] + tail, 1)


# Tế bào khác lớp đông nhất trong ảnh.
def minority_mask(y):
    """Tế bào có nhãn KHÁC nhãn đông nhất (trong các tế bào có nhãn) của ảnh."""
    lab = y[y >= 0]
    if len(lab) == 0:
        return np.zeros(len(y), bool)
    maj = np.bincount(lab, minlength=N_CLS).argmax()
    return (y >= 0) & (y != maj)


# Các chỉ số đánh giá.
def scores(y, logits, minority):
    """macro-F1 / accuracy / accuracy của tế bào khác số đông / log-loss trên tế bào có nhãn."""
    from t31_fusion import macro_f1
    m = y >= 0
    p = logits[m].argmax(1); yy = y[m]
    lp = logits[m] - np.log(np.exp(logits[m] - logits[m].max(1, keepdims=True)).sum(1, keepdims=True)) - logits[m].max(1, keepdims=True)
    return dict(macro_f1=macro_f1(yy, p), acc=float(np.mean(p == yy)),
                acc_minority=float(np.mean(logits[minority].argmax(1) == y[minority])) if minority.any() else float("nan"),
                logloss=float(-np.mean(lp[np.arange(len(yy)), yy])))


# Bù việc đã bỏ bớt mẫu NILM.
def nilm_bias(logits):
    """Bù việc chỉ giữ 25 % nút NILM trong loss của tầng 4: cộng log(1 / NILM_KEEP) vào logit NILM."""
    out = logits.copy(); out[:, NILM_ID] += np.log(1.0 / NILM_KEEP)
    return out


# Ghi file dự đoán.
def write_preds(graphs, logits, ords, name):
    """logits / ords: list theo ảnh (N, 8) / (N,). Ghi <RIVA3_WORK>/stage4/pred_<name>.csv (toạ độ hình học)."""
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    parts = []
    for g, L, O in zip(graphs, logits, ords):
        d = pd.DataFrame(dict(node_id=g["node_id"], image_filename=g["name"], split=g["split"], x=g["xy"][:, 0], y=g["xy"][:, 1],
                              det_score=g["det_raw"], source_gt=g["source_gt"], y_label=g["y"], ord=O, plab=g["plab"].mean(1)))
        d = d.join(pd.DataFrame(L, columns=[f"logit_{c}" for c in range(N_CLS)]))
        if g.get("plora") is not None:                                    # xác suất LoRA (t56) để trộn ở tầng 5
            d = d.join(pd.DataFrame(g["plora"], columns=[f"plora_{c}" for c in range(N_CLS)]))
        parts.append(d)
    out = PRED_DIR / f"pred_{name}.csv"
    pd.concat(parts, ignore_index=True).to_csv(out, index=False, float_format="%.5f")
    return out


# In báo cáo.
def report(graphs, logits, title):
    y = np.concatenate([g["y"] for g in graphs]); L = np.concatenate(logits)
    mino = np.concatenate([minority_mask(g["y"]) for g in graphs])
    s = scores(y, L, mino)
    print(f"{title}: macro-F1 {s['macro_f1']:.4f} | acc {s['acc']:.4f} | acc tế bào khác số đông {s['acc_minority']:.4f} "
          f"(n = {int(mino.sum())}) | log-loss {s['logloss']:.4f}")
    return s
