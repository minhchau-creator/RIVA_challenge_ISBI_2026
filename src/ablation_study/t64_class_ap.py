"""AP từng lớp trên val (bộ chấm chính thức) của một file kết quả t51 / t55 -> lớp nào kéo mAP xuống, và nếu nâng AP của vài lớp
(ví dụ ASCUS, ASCH) lên mức X thì mAP tăng bao nhiêu (mAP = trung bình AP của 8 lớp => mỗi lớp nặng 1/8).

Chạy:  python src/ablation_study/t64_class_ap.py --res outputs/pipeline_3/t51_submit/results_val.csv --focus ASCUS ASCH
Kết quả: <RIVA3_OUT>/t64_class_ap/<tên file>.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import OUT, ANN_DIR, CLASSES
from t51_submit import official_map

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True, help="csv dự đoán trên val: image_filename, x, y, width, height, conf, class")
    ap.add_argument("--focus", nargs="*", default=["ASCUS", "ASCH"], help="các lớp muốn xem 'nếu nâng AP thì mAP tăng bao nhiêu'")
    a = ap.parse_args()
    pred = pd.read_csv(a.res)
    pred = pred.drop(columns=[c for c in ("id",) if c in pred])
    gts = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]
    gts = gts[gts.image_filename.isin(set(pred.image_filename))]
    tot = official_map(pred, gts)
    rows = []
    for c, name in enumerate(CLASSES):                                     # AP 1 lớp = mAP khi chỉ giữ dự đoán và GT của lớp đó
        g, p = gts[gts["class"] == c], pred[pred["class"] == c]
        m = official_map(p, g) if len(g) else {"map": float("nan"), "map_50": float("nan"), "map_75": float("nan")}
        rows.append(dict(lớp=name, số_GT=len(g), số_dòng_dự_đoán=len(p), AP=m["map"], AP50=m["map_50"], AP75=m["map_75"]))
    t = pd.DataFrame(rows)
    print(f"mAP chính thức: {tot['map']:.4f} (mAP50 {tot['map_50']:.4f}) | trung bình AP 8 lớp: {t.AP.mean():.4f}")
    print(t.round(4).to_string(index=False))
    n = int(t.AP.notna().sum())                                            # bộ chấm chỉ tính lớp có GT
    foc = t[t.lớp.isin(a.focus) & t.AP.notna()]
    rest = t[~t.lớp.isin(a.focus)].AP.mean()
    print(f"\nNếu nâng AP của {', '.join(foc.lớp)} (hiện {', '.join(f'{v:.3f}' for v in foc.AP)}) — mỗi lớp nặng 1/{n} của mAP:")
    for target in (0.05, 0.10, 0.15, rest):
        gain = (foc.AP.clip(lower=target) - foc.AP).sum() / n
        lab = f"{target:.2f}" if target != rest else f"{target:.3f} (= TB các lớp còn lại)"
        print(f"  lên {lab:32s} -> mAP +{gain:.4f}")
    d = OUT / "t64_class_ap"; d.mkdir(parents=True, exist_ok=True)
    t.to_csv(d / f"{Path(a.res).stem}.csv", index=False, float_format="%.4f")
    print("->", d / f"{Path(a.res).stem}.csv")
