"""D3 · TTA CHO DETECTOR: chạy lại RT-DETR (cùng checkpoint, 600 query, 500 điểm) trên ảnh LẬT ngang / dọc / cả hai, đưa toạ độ về ảnh gốc,
rồi CHẤM LẠI điểm det của MỖI detection hiện có: det_tta = trung bình(det gốc, điểm của bản lật gần nhất trong --r px [0 nếu bản lật không thấy]).
Không đổi vị trí / tập detection -> giữ nguyên v6, chỉ thay cột det_score -> stage4/pred_<--preds>_dtta.csv cho t51 (hậu xử lý v8).
Bước 1 (GPU, ~5–10 phút cho val + test):  python -u .../t125_det_tta.py predict
Bước 2 (CPU, ~1 phút):                    python -u .../t125_det_tta.py rescore [--preds MS_bg_t90_flat_allR_cw0] [--r 6]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, S, image_path, images_of   # noqa: E402

FLIPS = {"h": (False, True), "v": (True, False), "hv": (True, True)}   # (lật dọc, lật ngang)


def predict(a):
    import cv2
    from tqdm import tqdm
    from ultralytics import RTDETR
    model = RTDETR(a.ckpt or str(WORK / "det_runs" / a.name / "weights/best.pt"))
    model.model.model[-1].num_queries = a.num_queries
    names = [n for s in a.splits for n in images_of(s)]; rows = {k: [] for k in FLIPS}
    for f in tqdm(names, mininterval=20):
        img = cv2.imread(str(image_path(f))); H, W = img.shape[:2]
        for k, (fv, fh) in FLIPS.items():
            x = img[::-1] if fv else img; x = x[:, ::-1] if fh else x
            r = model.predict(np.ascontiguousarray(x), imgsz=S, conf=a.conf, max_det=a.max_det, device=a.device, verbose=False)[0]
            b = r.boxes.xyxy.cpu().double().numpy(); sc = r.boxes.conf.cpu().double().numpy()
            cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
            if fh:
                cx = W - cx
            if fv:
                cy = H - cy
            rows[k] += [(f, x_, y_, s_) for x_, y_, s_ in zip(cx, cy, sc)]
    for k, rr in rows.items():
        pd.DataFrame(rr, columns=["image_filename", "x", "y", "score"]).to_csv(WORK / f"raw_dtta_{k}.csv", index=False, float_format="%.6f")
    print(f"{len(names)} ảnh × {len(FLIPS)} phép lật -> raw_dtta_{{{','.join(FLIPS)}}}.csv", flush=True)


def rescore(a):
    p = pd.read_csv(WORK / "stage4" / f"pred_{a.preds}.csv"); xy = p[["x", "y"]].to_numpy(np.float64); d0 = p.det_score.to_numpy(np.float64); acc, n = d0.copy(), 1
    for k in FLIPS:
        r = pd.read_csv(WORK / f"raw_dtta_{k}.csv"); by = {f: g for f, g in r.groupby("image_filename")}; s = np.zeros(len(p))
        for f, idx in p.groupby("image_filename").indices.items():
            g = by.get(f)
            if g is None or not len(g):
                continue
            d, j = cKDTree(g[["x", "y"]].to_numpy(np.float64)).query(xy[idx]); ok = d <= a.r; s[idx[ok]] = g.score.to_numpy()[j[ok]]
        print(f"   lật {k}: {np.mean(s > 0):.1%} detection được bản lật thấy lại (<= {a.r:g} px); tương quan điểm {np.corrcoef(d0[s > 0], s[s > 0])[0, 1]:.3f}", flush=True)
        acc += s; n += 1
    p["det_score"] = np.clip(acc / n, 1e-6, 1)
    p.to_csv(WORK / "stage4" / f"pred_{a.preds}_dtta.csv", index=False, float_format="%.6f")
    print(f"-> pred_{a.preds}_dtta.csv | det trung vị gốc {np.median(d0):.4f} -> TTA {np.median(p.det_score):.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["predict", "rescore"])
    ap.add_argument("--name", default="rtdetr_x_nbs16"); ap.add_argument("--ckpt", default=""); ap.add_argument("--splits", nargs="+", default=["val", "test", "final"])
    ap.add_argument("--num_queries", type=int, default=600); ap.add_argument("--max_det", type=int, default=500); ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--device", default="0"); ap.add_argument("--preds", default="MS_bg_t90_flat_allR_cw0"); ap.add_argument("--r", type=float, default=6.0)
    a = ap.parse_args(); {"predict": predict, "rescore": rescore}[a.cmd](a)
