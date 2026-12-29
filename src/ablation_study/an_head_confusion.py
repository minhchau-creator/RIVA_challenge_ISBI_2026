"""So độ phân loại (argmax, không τ) của các head trên tế bào VAL có nhãn — SẠCH cho phân loại (v5 / head không thấy nhãn val; chỉ det Co-DETR bị rò).
Chạy:  bash -c "source configs/riva_env.sh && python -u src/ablation_study/an_head_confusion.py MS_bgC_t90_flat_allR_cw0 MS_bgC_t90_flat_allR_tabpfn"
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, CLASSES   # noqa: E402

rows = []
for n in sys.argv[1:]:
    P = pd.read_csv(WORK / "stage4" / f"pred_{n}.csv"); P = P[(P.split == "val") & (P.y_label >= 0) & (P.y_label < len(CLASSES))]
    y = P.y_label.to_numpy(int); z = P[[f"logit_{c}" for c in range(len(CLASSES))]].to_numpy().argmax(1)
    C = pd.crosstab(pd.Categorical([CLASSES[i] for i in y], CLASSES), pd.Categorical([CLASSES[i] for i in z], CLASSES), rownames=["thật"], colnames=["đoán"], dropna=False)
    rec = np.diag(C.to_numpy()) / np.maximum(C.to_numpy().sum(1), 1); prec = np.diag(C.to_numpy()) / np.maximum(C.to_numpy().sum(0), 1)
    f1 = 2 * rec * prec / np.maximum(rec + prec, 1e-9)
    rows.append(dict(head=n, n=len(y), acc=float((y == z).mean()), macro_F1=float(f1.mean()), **{f"R_{c}": r for c, r in zip(CLASSES, rec)}))
    print(f"\n== {n}: {len(y)} tế bào val | acc {(y == z).mean():.3f} | macro-F1 {f1.mean():.3f}\n" + C.to_string(), flush=True)
pd.set_option("display.width", 250); print("\n== recall từng lớp\n" + pd.DataFrame(rows).round(3).to_string(index=False), flush=True)
