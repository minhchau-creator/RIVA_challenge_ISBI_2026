"""T175: chấm ablation loss "mức nặng" trên fold giữ lại (dự đoán *_oof.csv của train_uni2h_lora.py).
  macro-F1, acc : phân loại 8 lớp.
  Trên 7 lớp có thứ tự NILM < INFL < ASCUS < LSIL < ASCH < HSIL < SCC (bỏ nhân ENDO, vì ENDO không nằm trên thang):
    MAE hạng = trung bình |hạng đoán - hạng thật| ; lỗi xa = tỉ lệ lệch >= 2 hạng. Càng thấp càng tốt, không phụ thuộc các mốc 0,05 ... 1,00.
    Nhân đoán thành ENDO không có hạng nên bị tính là lệch 6 hạng (mức tệ nhất).
  KTC 95 %: bootstrap theo slide, so từng biến thể với mốc.
Chạy: python -u src/experiments/t175_ord_score.py --ref ms_ord05 --runs ms_ord05 ms_ord0 ms_ordDeu
"""
import argparse
import glob

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from config import CLASSES, OUT, load_annotations, slide_of

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--ref", required=True)
ap.add_argument("--dir", default=str(OUT / "t62_mslora")); ap.add_argument("--nboot", type=int, default=1000)
a = ap.parse_args()

SCALE = ["NILM", "INFL", "ASCUS", "LSIL", "ASCH", "HSIL", "SCC"]
RANK = np.array([SCALE.index(c) if c in SCALE else -1 for c in CLASSES])
ann = load_annotations().reset_index(drop=True)          # cùng thứ tự với gid lúc train


def load(run):
    files = sorted(glob.glob(f"{a.dir}/{run}_folds*_oof.csv"))
    assert files, f"chưa có {a.dir}/{run}_folds*_oof.csv"
    return pd.concat([pd.read_csv(f) for f in files]).drop_duplicates("gid").sort_values("gid").reset_index(drop=True)


def measure(y, p):
    s = RANK[y] >= 0
    e = np.where(RANK[p[s]] >= 0, np.abs(RANK[p[s]] - RANK[y[s]]), len(SCALE) - 1)
    f1 = f1_score(y, p, labels=np.unique(y), average="macro", zero_division=0)
    return np.array([f1, (y == p).mean(), e.mean(), (e >= 2).mean()])


runs = {r: load(r) for r in a.runs}
gid = runs[a.ref].gid.to_numpy(); y = runs[a.ref].label.to_numpy()
assert all(np.array_equal(d.gid, gid) for d in runs.values()), "các biến thể không cùng tập nhân (khác fold?)"
assert (ann["class"].to_numpy()[gid] == y).all(), "gid không khớp bảng nhãn"
slide = ann.image_filename.iloc[gid].map(slide_of).to_numpy()
groups = [np.flatnonzero(slide == s) for s in np.unique(slide)]
rng = np.random.default_rng(0)
boots = [np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))]) for _ in range(a.nboot)]
names = ["macro-F1", "acc", "MAE hạng", "lỗi xa"]
pr = runs[a.ref].pred.to_numpy(); base = measure(y, pr); base_b = np.array([measure(y[b], pr[b]) for b in boots])
print(f"{len(y)} nhân, {len(groups)} slide, fold {sorted(runs[a.ref].fold.unique())} | mốc {a.ref}: " + " | ".join(f"{n} {v:.4f}" for n, v in zip(names, base)))
for r, d in runs.items():
    if r == a.ref:
        continue
    p = d.pred.to_numpy(); m = measure(y, p); diff = np.array([measure(y[b], p[b]) for b in boots]) - base_b
    print(f"\n{r}  (chênh so với {a.ref})")
    for k, n in enumerate(names):
        lo, hi = np.percentile(diff[:, k], [2.5, 97.5])
        print(f"   {n:<9} {m[k]:.4f}  {m[k] - base[k]:+.4f}  [{lo:+.4f}, {hi:+.4f}]" + ("  <- khác biệt rõ" if lo > 0 or hi < 0 else ""))
print("\n=== DONE t175 chấm")
