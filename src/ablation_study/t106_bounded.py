"""R1a · GIỚI HẠN HẬU KỲ kiểu HieraNuc cho v6 (không train gì, CPU, ~1 phút + t51).
v6 (HGB flat_allR) = v5 + 'hiệu chỉnh' không giới hạn. Ở đây: Δ = log p_v6(c | tb) − log p_v5(c | tb) (mỗi detection, 8 lớp),
ℓ = log p_v5 + c · tanh(Δ / c)  -> mỗi logit lệch khỏi v5 tối đa ±c (c -> ∞ = v6, c -> 0 = v5). Giống ℓ = ℓ_base + tanh(r) của HieraNuc (c = 1).
In phân bố |Δ| và tỉ lệ argmax bị lật theo c; ghi stage4/pred_<base>_b<c>.csv cho t51 (p_tb / plab giữ nguyên v5 như v6).
Chạy:  python -u src/ablation_study/t106_bounded.py [--v6 MS_bg_t90_flat_allR_cw0] [--c 0.5 1 2 3]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, CLASSES   # noqa: E402

COLS = [f"logit_{c}" for c in range(len(CLASSES))]


def logsm(L):
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


def main(a):
    S = WORK / "stage4"; p5 = pd.read_csv(S / f"pred_{a.v5}.csv"); p6 = pd.read_csv(S / f"pred_{a.v6}.csv")
    assert len(p5) == len(p6) and (p5.image_filename.to_numpy() == p6.image_filename.to_numpy()).all() and np.allclose(p5.x, p6.x), "2 file pred không cùng thứ tự detection"
    L5, L6 = logsm(p5[COLS].to_numpy(np.float64)), logsm(p6[COLS].to_numpy(np.float64)); D = L6 - L5
    val = (p5.split == "val").to_numpy() if "split" in p5 else np.ones(len(p5), bool)
    ad = np.abs(D[val]); a5, a6 = L5.argmax(1), L6.argmax(1)
    print(f"[t106] {len(p5)} detection (val {val.sum()}) | |Δ| trung vị {np.median(ad):.3f}, p90 {np.quantile(ad, .9):.3f}, p99 {np.quantile(ad, .99):.3f} | "
          f"tỉ lệ ô |Δ| > 1: {np.mean(ad > 1):.1%} | v6 lật argmax so với v5: {np.mean(a5[val] != a6[val]):.1%} detection val", flush=True)
    print("[t106] |Δ| trung vị theo lớp: " + ", ".join(f"{n} {np.median(ad[:, k]):.2f}" for k, n in enumerate(CLASSES)), flush=True)
    for c in a.c:
        Lb = L5 + c * np.tanh(D / c); ab = Lb.argmax(1)
        out = p6.copy(); out[COLS] = Lb; tag = f"{a.v6}_b{c:g}"
        out.to_csv(S / f"pred_{tag}.csv", index=False, float_format="%.5f")
        print(f"[t106] c={c:g}: argmax khác v5 {np.mean(ab[val] != a5[val]):.1%}, khác v6 {np.mean(ab[val] != a6[val]):.1%} (val) -> pred_{tag}.csv", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--v5", default="MS_bg"); ap.add_argument("--v6", default="MS_bg_t90_flat_allR_cw0")
    ap.add_argument("--c", type=float, nargs="+", default=[0.5, 1, 2, 3])
    main(ap.parse_args())
