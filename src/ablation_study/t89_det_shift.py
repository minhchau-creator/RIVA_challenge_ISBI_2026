"""CHẨN ĐOÁN: detection trên ảnh TRAIN có "dễ" hơn trên ảnh val không? RT-DETR train một lần trên cả tập train, nên ảnh train là in-sample với detector (chỉ model phân loại là OOF).
So train (pred_<--oof>) với val (pred_<--base>): số detection / ảnh, tỉ lệ detection ghép GT, phân bố det_score, plab, AUC của det_score và plab khi tách detection-thật khỏi detection-nền, số detection thật / GT.
Chạy:  python -u src/ablation_study/t89_det_shift.py   Kết quả in ra màn hình.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, ANN_DIR   # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--oof", default="MS_bg_oofall"); ap.add_argument("--base", default="MS_bg"); ap.add_argument("--min_det", type=float, default=0.01); a = ap.parse_args()
rows = []
for sp, name in (("train", a.oof), ("val", a.base)):
    d = pd.read_csv(WORK / "stage4" / f"pred_{name}.csv"); d = d[(d.split == sp) & ~d.source_gt.astype(bool) & (d.det_score >= a.min_det)]; y = d.y_label.to_numpy() >= 0; g = pd.read_csv(ANN_DIR / f"{sp}.csv"); n_im = d.image_filename.nunique()
    q = np.quantile(d.det_score[y], [0.25, 0.5, 0.75]); b = np.quantile(d.det_score[~y], [0.5, 0.9, 0.99])
    rows.append(dict(split=sp, anh=n_im, det_moi_anh=len(d) / n_im, ghep_gt_pct=100 * y.mean(), gt_moi_anh=len(g) / g.image_filename.nunique(), det_that_tren_gt=y.sum() / len(g), det_that_p25=q[0], det_that_p50=q[1], det_that_p75=q[2], det_nen_p50=b[0], det_nen_p90=b[1], det_nen_p99=b[2], AUC_det=roc_auc_score(y, d.det_score), AUC_plab=roc_auc_score(y, d.plab), plab_that=d.plab[y].median(), plab_nen=d.plab[~y].median()))
pd.set_option("display.width", 200); print(pd.DataFrame(rows).set_index("split").T.round(3).to_string(), flush=True)
