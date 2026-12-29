"""AP TỪNG LỚP trên val bằng bộ chấm chính thức (torchmetrics class_metrics=True), đọc thẳng results_val.csv mà t51 đã ghi (đúng pipeline nộp bài: top-8, gộp 16 px, τ ...).
Chạy:  python src/stage3/t92_class_ap.py t51_v5_tau1 t51_t90_flat_all_tau1 [...]     (tên thư mục trong <RIVA3_OUT>, cột đầu là mốc)
Kết quả: in bảng AP50-95 từng lớp + chênh lệch so với cột đầu; <RIVA3_OUT>/t92_class_ap.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import OUT, METRICS_DIR, ANN_DIR, CLASSES   # noqa: E402

for p in (METRICS_DIR.parent, METRICS_DIR):
    sys.path.insert(0, str(p))
try:
    from riva_metrics import RIVA3C_Tester
except ImportError:
    from metrics import RIVA3C_Tester


# Tính AP từng lớp bằng bộ chấm chính thức.
def class_ap(pred, gts):
    r = RIVA3C_Tester.compute_mAP(pred, gts, class_metrics=True)
    ap = dict(zip([int(c) for c in r["classes"].tolist()], [float(v) for v in r["map_per_class"].tolist()]))
    return {"mAP": float(r["map"]), **{c: ap.get(i, float("nan")) for i, c in enumerate(CLASSES)}}


# In bảng so sánh AP giữa các bản.
if __name__ == "__main__":
    dirs = sys.argv[1:] or ["t51_v5_tau1", "t51_t90_flat_all_tau1"]
    gts = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]; cols = {}
    for d in dirs:
        p = OUT / d / "results_val.csv"
        if not p.exists():
            print(f"THIẾU {p}", flush=True); continue
        cols[d] = class_ap(pd.read_csv(p), gts); print(f"xong {d}: mAP {cols[d]['mAP']:.4f}", flush=True)
    T = pd.DataFrame(cols); T.insert(0, "n_GT", [len(gts)] + [int((gts["class"] == i).sum()) for i in range(len(CLASSES))])
    ref = next(iter(cols))
    for d in list(cols)[1:]:
        T[f"Δ {d}"] = T[d] - T[ref]
    pd.set_option("display.width", 250); print("\nAP50-95 từng lớp (val RIVA), Δ so với " + ref + ":\n" + T.round(4).to_string())
    T.to_csv(OUT / "t92_class_ap.csv", float_format="%.4f"); print("->", OUT / "t92_class_ap.csv", flush=True)
