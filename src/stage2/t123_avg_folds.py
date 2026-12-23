"""Gộp pred_<name>_f{0..4}.csv (mỗi file = 1 model fold) thành pred_<name>.csv = trung bình xác suất CHUNG 9 lớp (như t62 --predict không --folds).
Tránh phải chạy predict TTA hai lần (một lần theo fold cho t90, một lần gộp cho t51). CPU, ~1 phút.
Chạy:  python -u src/stage2/t123_avg_folds.py --name MS_bgT
"""
# THƯ VIỆN
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, N_FOLDS, CLASSES   # noqa: E402

COLS = [f"logit_{c}" for c in range(len(CLASSES))]


# Lấy trung bình xác suất của 5 mô hình fold.
def main(a):
    S = WORK / "stage4"; dfs = [pd.read_csv(S / f"pred_{a.name}_f{f}.csv") for f in range(N_FOLDS)]
    for d in dfs[1:]:
        assert (d.node_id.to_numpy() == dfs[0].node_id.to_numpy()).all(), "các fold phải cùng thứ tự nút"
    J, bg = 0, 0
    for d in dfs:
        L = d[COLS].to_numpy(np.float64); p = np.exp(L - L.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        pl = d.plab.to_numpy(np.float64); J = J + pl[:, None] * p; bg = bg + (1 - pl)
    J /= len(dfs); bg /= len(dfs); pl = np.clip(1 - bg, 1e-6, 1); pc = J / pl[:, None]
    out = dfs[0].copy(); out[COLS] = np.log(np.clip(pc, 1e-9, None)); out["plab"] = pl
    out.to_csv(S / f"pred_{a.name}.csv", index=False, float_format="%.5f"); print(f"-> pred_{a.name}.csv ({len(out)} nút, {len(dfs)} fold)", flush=True)


# Đọc tham số dòng lệnh.
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True)
    main(ap.parse_args())
