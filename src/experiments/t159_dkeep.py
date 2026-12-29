"""T159 đối chứng: D_keep = cùng cách ghi file "keep" của T159 nhưng Δ = 0 (s′ = s_c Co-DETR, không head).
Nộp file này: ≈ 0.209 -> cách ghi đúng, lỗi ở head | ≈ 0.15 -> lỗi ở cách dựng file keep trên ảnh final.
In thêm: số nút / ảnh final, ảnh final KHÔNG có nút nào, so với file t148_D.
Chạy:  python -u src/experiments/t159_dkeep.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_S = Path(__file__).resolve().parents[1]
for _p in (_S, _S / "stage2", _S / "stage3", _S / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from config import WORK, OUT, ANN_DIR, images_of   # noqa: E402
from t51_submit import official_map, make_rows   # noqa: E402
from t147_s1_diag import q_raw   # noqa: E402

K = pd.read_csv(WORK / "t76" / "ms_bgT1" / "keepers.csv"); Ke = K[K.split != "train"].reset_index(drop=True)
S = q_raw(Ke, pd.read_csv(WORK / "raw_top1cls.csv")); names = set(images_of("final"))
rows = lambda m: make_rows(Ke[m].reset_index(drop=True).assign(det_score=1.0), S[m], 8, 1.0, 100, 0.0, 8)
val = (Ke.split == "val").to_numpy(); fin = Ke.image_filename.isin(names).to_numpy() & ~val
gt = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]; gt = gt[gt.image_filename.isin(set(Ke.image_filename[val]))]
rv = rows(val); print(f"val D_keep: {official_map(rv[['image_filename', 'x', 'y', 'width', 'height', 'conf', 'class']], gt)['map']:.4f}", flush=True)
print(f"split nút eval: {Ke.split.value_counts().to_dict()} | ảnh final: {len(names)}, có nút: {Ke[fin].image_filename.nunique()}, "
      f"ảnh final KHÔNG có nút: {len(names - set(Ke[fin].image_filename))} | nút / ảnh final {fin.sum() / max(Ke[fin].image_filename.nunique(), 1):.0f} vs val {val.sum() / Ke[val].image_filename.nunique():.0f}", flush=True)
sub = rows(fin); sub.insert(0, "id", np.arange(len(sub))); d = OUT / "t159_Dkeep"; d.mkdir(parents=True, exist_ok=True); sub.to_csv(d / "results_final.csv", index=False)
print(f"-> {d / 'results_final.csv'}  ({sub.image_filename.nunique()} ảnh, {len(sub)} dòng)", flush=True)
for nm in ("t148_D", "t159_full_keep"):
    f = OUT / nm / "results_final.csv"
    if f.exists():
        t = pd.read_csv(f); print(f"   {nm}: {t.image_filename.nunique()} ảnh, {len(t)} dòng | ảnh chung với D_keep {len(set(t.image_filename) & set(sub.image_filename))}", flush=True)
print("=== DONE t159_dkeep", flush=True)
