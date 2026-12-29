"""BỘ CHẤM mAP50-95 DÙNG CHUNG CHO MỌI STAGE (bộ chấm chính thức của cuộc thi, riva_metrics).

Đặt ở src/ (cạnh config.py) để stage nào cũng import được mà không phải import ngược sang stage khác:
  stage 1  co-detr/eval_points.py       chấm riêng detector trên val
  stage 3  submission.py, logit_fusion, train_end_to_end, cervix_e2e_model, per_class_ap.py
"""
import sys

from config import METRICS_DIR


# Nạp lớp chấm điểm chính thức (thư mục riva_metrics, file riva_metrics.py hoặc metrics.py).
def load_official_tester():
    for p in (METRICS_DIR.parent, METRICS_DIR):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    try:
        from riva_metrics import RIVA3C_Tester
    except ImportError:
        from metrics import RIVA3C_Tester
    return RIVA3C_Tester


# Chấm mAP50-95 bằng bộ chấm chính thức.
def official_map(preds, gts):
    """mAP@[.5:.95] bằng bộ chấm chính thức (riva_metrics)."""
    res = load_official_tester().compute_mAP(preds, gts)
    return {k: float(res[k]) for k in ("map", "map_50", "map_75")}
