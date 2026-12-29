"""TẦNG 1 · bước 1 — Đo độ lệch có hệ thống của nhãn: b = trung bình (GT - tâm khối nhân), chỉ trên tập TRAIN.
Chỉ lấy GT nằm trong một mask nhân có diện tích bình thường và cách tâm khối < 10 px (loại ca mask sai / tế bào ghép).
b được dùng để đổi nhãn sang toạ độ hình học (p = GT - b) trước mọi phép lật/xoay, và cộng lại ở đầu ra (xem config.py).
In thêm b đo trên val để kiểm tra độ ổn định, và b theo từng nhãn.

Chạy:  python src/stage0/estimate_label_bias.py            (cần nuclei.csv của nuclei_table.py)
Kết quả: <RIVA3_WORK>/label_bias.json  {bx, by, ...}
"""
# THƯ VIỆN
import json

import numpy as np
import pandas as pd

from config import WORK, BIAS_FILE, load_annotations, load_mask

# Nhãn cách tâm nhân quá 10 px thì coi là ghép sai, bỏ qua.
MAX_D = 10.0


# Với mỗi nhãn, tính nó lệch tâm nhân bao nhiêu (dx, dy).
def offsets(ann, nuc, area_rng):
    rows = []
    by_img = dict(tuple(nuc.groupby("image_filename")))
    for f, g in ann.groupby("image_filename"):
        m = load_mask(f)
        if m is None or f not in by_img:
            continue
        t = by_img[f].set_index("nuc_id")
        ids = m[np.clip(g.y.to_numpy().astype(int), 0, 1023), np.clip(g.x.to_numpy().astype(int), 0, 1023)]
        for (x, y, c), i in zip(g[["x", "y", "class_name"]].itertuples(index=False), ids):
            if i == 0 or i not in t.index:
                continue
            r = t.loc[i]
            if not (area_rng["area_min"] <= r.area <= area_rng["area_max"]):
                continue
            dx, dy = x - r.cx, y - r.cy
            if np.hypot(dx, dy) < MAX_D:
                rows.append((f, c, dx, dy))
    return pd.DataFrame(rows, columns=["image_filename", "label", "dx", "dy"])


# Tóm tắt: trung bình, trung vị và khoảng tin cậy của độ lệch.
def summary(d):
    n = len(d)
    return dict(n=n, bx=float(d.dx.mean()), by=float(d.dy.mean()),
                ci_x=float(1.96 * d.dx.std() / np.sqrt(n)), ci_y=float(1.96 * d.dy.std() / np.sqrt(n)),
                med_x=float(d.dx.median()), med_y=float(d.dy.median()))


# CHƯƠNG TRÌNH CHÍNH: đo trên train (để dùng) và val (để kiểm tra), rồi lưu label_bias.json.
if __name__ == "__main__":
    nuc = pd.read_csv(WORK / "nuclei.csv")
    area_rng = json.loads((WORK / "nuclei_area_range.json").read_text())
    ann = load_annotations()
    res = {}
    for split in ("train", "val"):
        d = offsets(ann[ann.split == split], nuc, area_rng)
        res[split] = summary(d)
        s = res[split]
        print(f"{split:5s} n={s['n']:6d}  b = ({s['bx']:+.3f} ± {s['ci_x']:.3f}, {s['by']:+.3f} ± {s['ci_y']:.3f}) px   "
              f"median = ({s['med_x']:+.3f}, {s['med_y']:+.3f})")
        if split == "train":
            print(d.groupby("label")[["dx", "dy"]].agg(["mean", "size"]).round(3).to_string())
    out = dict(bx=res["train"]["bx"], by=res["train"]["by"], train=res["train"], val=res["val"],
               note="b = mean(GT - nucleus centroid) trên train; toạ độ hình học = nhãn - b")
    BIAS_FILE.write_text(json.dumps(out, indent=1))
    print(f"-> {BIAS_FILE}  (b = ({out['bx']:+.3f}, {out['by']:+.3f}); nếu lật dọc bằng 1024 - y mà không bỏ b, nhãn lệch {2 * abs(out['by']):.2f} px)")
