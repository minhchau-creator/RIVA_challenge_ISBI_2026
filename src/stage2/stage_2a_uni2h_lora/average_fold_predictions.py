"""TRUNG BÌNH 5 FOLD v5: pred_<tên>_f0..f4.csv -> pred_<tên>.csv (trung bình xác suất CHUNG 9 lớp).

Fold f cho p_tb^(f) và p^(f)(c | tb). Trung bình đúng là trung bình xác suất chung:
    J_c = TB_f [ p_tb^(f) · p^(f)(c | tb) ] ,   p_tb = 1 − TB_f [ 1 − p_tb^(f) ] ,   p(c | tb) = J_c / p_tb.
Chạy:  python -u src/stage2/stage_2a_uni2h_lora/average_fold_predictions.py --name MS_bgT1
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import N_FOLDS   # noqa: E402
from stage2.stage_2a_uni2h_lora.prediction_files import LOGIT_COLS, PRED_DIR, softmax   # noqa: E402


def average_folds(cond_probs, cell_probs):
    """cond_probs: list mảng (N, 8) p(c | tb) của từng fold; cell_probs: list mảng (N,) p_tb.
    Trả (log p(c | tb) trung bình (N, 8), p_tb trung bình (N,))."""
    joint = sum(pt[:, None] * pc for pc, pt in zip(cond_probs, cell_probs)) / len(cond_probs)
    background = sum(1 - pt for pt in cell_probs) / len(cell_probs)
    ptb = np.clip(1 - background, 1e-6, 1)
    return np.log(np.clip(joint / ptb[:, None], 1e-9, None)), ptb


def main(name):
    dfs = [pd.read_csv(PRED_DIR / f"pred_{name}_f{f}.csv") for f in range(N_FOLDS)]
    for d in dfs[1:]:
        assert (d.node_id.to_numpy() == dfs[0].node_id.to_numpy()).all(), "các fold phải cùng thứ tự nút"
    log_pc, ptb = average_folds([softmax(d[LOGIT_COLS].to_numpy(np.float64)) for d in dfs], [d.plab.to_numpy(np.float64) for d in dfs])
    out = dfs[0].copy(); out[LOGIT_COLS] = log_pc; out["plab"] = ptb
    out.to_csv(PRED_DIR / f"pred_{name}.csv", index=False, float_format="%.5f")
    print(f"-> pred_{name}.csv ({len(out)} nút, {len(dfs)} fold)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True)
    main(ap.parse_args().name)
