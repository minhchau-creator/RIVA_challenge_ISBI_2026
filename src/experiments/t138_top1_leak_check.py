"""T138 · Kiểm tra đội hạng 1 (jht010312) có train trên VAL không, KHÔNG cần train lại: chấm checkpoint của họ trên ảnh TRAIN và ảnh VAL.
Ý tưởng: model đã thấy ảnh nào thì mAP trên ảnh đó cao vọt (học thuộc). Nếu val chỉ dùng để chọn checkpoint (như config công bố)
-> mAP val ≈ mAP prelim test trên leaderboard (0.2273) và THẤP hơn hẳn mAP train. Nếu họ train cả trên val -> mAP val ≈ mAP train.
So thêm (--extra): bản TỰ TRAIN LẠI theo config của họ (run_top1_retrain.sh) -> mAP val phải ≈ checkpoint của họ nếu họ làm đúng như công bố;
  Center-DETR của đội Kong (công khai train trên train + val) -> đối chứng "đã thấy val".
Đầu vào: <WORK>/top1_raw.csv (val / test / final, từ run_top1_det.sh) + <WORK>/top1_raw_train.csv (run_t138.sh), toạ độ NHÃN, cột conf, class.
Chạy:  python -u src/experiments/t138_top1_leak_check.py [--extra top1_trainlai:top1re_raw.csv]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage3"))
from config import WORK, ANN_DIR   # noqa: E402
from t51_submit import official_map   # noqa: E402


def score(raw, gt, agnostic=False):
    p = raw[raw.image_filename.isin(set(gt.image_filename))].copy()
    if agnostic:
        p["class"] = 0; gt = gt.assign(**{"class": 0})
    p = p.sort_values("conf", ascending=False).groupby(["image_filename", "class"]).head(100)   # giới hạn 100 box / lớp / ảnh như bộ chấm
    pr = p[["image_filename", "x", "y"]].assign(width=100.0, height=100.0, conf=p.conf.to_numpy(), **{"class": p["class"].to_numpy()})
    return official_map(pr, gt[["image_filename", "x", "y", "width", "height", "class"]])


def main(a):
    gts = {s: pd.read_csv(ANN_DIR / f"{s}.csv") for s in ("train", "val")}
    rows = []
    dets = [("top1 (jht010312)", ["top1_raw_train.csv", "top1_raw.csv"])] + [(e.split(":")[0], e.split(":")[1].split(",")) for e in a.extra]
    for name, files in dets:
        fs = [WORK / f for f in files if (WORK / f).exists()]
        if not fs:
            print(f"!! {name}: không thấy {files} trong {WORK}", flush=True); continue
        raw = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        for s, gt in gts.items():
            if raw.image_filename.isin(set(gt.image_filename)).sum() == 0:
                print(f"   {name}: chưa có dự đoán cho ảnh {s}", flush=True); continue
            m = score(raw, gt); m0 = score(raw, gt, agnostic=True)
            rows.append(dict(detector=name, split=s, n_anh=int(raw[raw.image_filename.isin(set(gt.image_filename))].image_filename.nunique()),
                             n_anh_gt=gt.image_filename.nunique(), mAP_8lop=m["map"], mAP50_8lop=m["map_50"], AP_khong_lop=m0["map"]))
            print(f"[t138] {name} | {s}: mAP 8 lớp {m['map']:.4f} | AP không lớp {m0['map']:.4f}", flush=True)
    R = pd.DataFrame(rows); R.to_csv(WORK / "t138_leak_check.csv", index=False)
    pd.set_option("display.width", 200); print("\n" + R.round(4).to_string(index=False), flush=True)
    t = R[R.detector.str.startswith("top1")].set_index("split")
    if {"train", "val"} <= set(t.index):
        g = t.loc["train", "mAP_8lop"] - t.loc["val", "mAP_8lop"]
        print(f"\nChênh train − val (top1): {g:+.4f}. Leaderboard prelim test của họ: 0.2273, final 0.1937.\n"
              "Đọc: val ≈ prelim test và train >> val -> val KHÔNG được dùng để train; val ≈ train >> prelim -> nghi train cả trên val.", flush=True)
    print(f"-> {WORK / 't138_leak_check.csv'}\n=== DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", nargs="*", default=[], help="detector khác để so, dạng tên:file1[,file2] trong WORK (cột image_filename,x,y,conf,class), "
                    "ví dụ top1_trainlai:top1re_raw.csv (bản tự train lại) hoặc kong:codetr_raw.csv (đối chứng train + val)")
    main(ap.parse_args())
