"""T144 · So các bản Co-DETR tự fine-tune (ft_base / ft_sord / ft_orcu ...) trên VAL, sâu hơn mAP tổng của t138:
  (1) AP từng lớp (bộ chấm chính thức, box 100x100, 100 box / lớp / ảnh như t138);
  (2) LỖI THỨ BẬC: mỗi GT ghép với dự đoán điểm cao nhất (mọi lớp) có tâm cách <= --r px -> lớp dự đoán -> acc, MAE hạng trên thang
      NILM < ASCUS < LSIL < ASCH < HSIL < SCC, tỉ lệ lỗi xa (|Δhạng| >= 2), ma trận nhầm lẫn — đúng thứ loss ORCU nhắm tới;
  (3) BOOTSTRAP GHÉP CẶP theo ảnh (cùng tập ảnh lấy lại cho mọi detector): khoảng tin cậy 95 % của chênh mAP so với --ref.
Chạy:  python -u src/experiments/t144_det_compare.py --dets top1:top1_raw.csv ft_base:ft_base_raw.csv ft_sord:ft_sord_raw.csv ft_orcu:ft_orcu_raw.csv
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage3"))
from config import WORK, ANN_DIR, CLASSES   # noqa: E402
from t51_submit import official_map   # noqa: E402

CHAIN = ["NILM", "ASCUS", "LSIL", "ASCH", "HSIL", "SCC"]
RANK = {CLASSES.index(c): i for i, c in enumerate(CHAIN)}


def prep(raw, imgs):
    p = raw[raw.image_filename.isin(imgs)]
    return p.sort_values("conf", ascending=False).groupby(["image_filename", "class"]).head(100)


def mAP(p, gt, cls=None):
    if cls is not None:
        p, gt = p[p["class"] == cls], gt[gt["class"] == cls]
        if len(gt) == 0:
            return np.nan
    pr = p[["image_filename", "x", "y"]].assign(width=100.0, height=100.0, conf=p.conf.to_numpy(), **{"class": p["class"].to_numpy()})
    return official_map(pr, gt[["image_filename", "x", "y", "width", "height", "class"]])["map"]


def match(p, gt, r):
    """GT -> lớp của dự đoán điểm cao nhất trong bán kính r (−1 nếu không có)."""
    out = np.full(len(gt), -1); P = {k: g for k, g in p.groupby("image_filename")}
    for i, (img, x, y) in enumerate(zip(gt.image_filename, gt.x, gt.y)):
        g = P.get(img)
        if g is None:
            continue
        d2 = (g.x.to_numpy() - x) ** 2 + (g.y.to_numpy() - y) ** 2; m = d2 <= r * r
        if m.any():
            out[i] = int(g["class"].to_numpy()[m][np.argmax(g.conf.to_numpy()[m])])
    return out


def resample(df, picks):
    return pd.concat([df[df.image_filename == im].assign(image_filename=f"{im}#{k}") for k, im in enumerate(picks)], ignore_index=True)


def main(a):
    t0 = time.time(); gt = pd.read_csv(ANN_DIR / "val.csv"); imgs = sorted(gt.image_filename.unique())
    dets = {}
    for e in a.dets:
        n, f = e.split(":")
        if not (WORK / f).exists():
            print(f"!! bỏ {n}: không thấy {WORK / f}", flush=True); continue
        dets[n] = prep(pd.read_csv(WORK / f), set(imgs))
    print(f"[t144] val {len(imgs)} ảnh, {len(gt)} GT | detector: {list(dets)}", flush=True)
    # (1) + (2)
    rows, conf = [], {}
    for n, p in dets.items():
        r = dict(detector=n, mAP=mAP(p, gt), AP_khong_lop=mAP(p.assign(**{"class": 0}), gt.assign(**{"class": 0})))
        r.update({f"AP_{c}": mAP(p, gt, i) for i, c in enumerate(CLASSES)})
        pc = match(p, gt, a.r); y = gt["class"].to_numpy(); hit = pc >= 0
        r["tim_thay"] = hit.mean(); r["acc_lop"] = (pc[hit] == y[hit]).mean()
        on = hit & np.isin(y, list(RANK)) & np.isin(pc, list(RANK))
        dr = np.abs(np.array([RANK[v] for v in y[on]]) - np.array([RANK[v] for v in pc[on]]))
        r["MAE_hang"] = dr.mean(); r["loi_xa"] = (dr >= 2).mean(); rows.append(r)
        conf[n] = pd.crosstab(pd.Series([CLASSES[v] for v in y[hit]], name="GT"), pd.Series([CLASSES[v] for v in pc[hit]], name="dự đoán"))
        print(f"   {n}: mAP {r['mAP']:.4f} | acc lớp {r['acc_lop']:.3f} | MAE hạng {r['MAE_hang']:.3f} | lỗi xa {r['loi_xa']:.3f}   ({time.time() - t0:.0f}s)", flush=True)
    R = pd.DataFrame(rows).set_index("detector")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\n=== (1) AP từng lớp + (2) lỗi thứ bậc (GT ghép dự đoán điểm cao nhất trong bán kính", a.r, "px)")
    print(R.round(4).to_string(), flush=True)
    for n in (a.ref, *[k for k in dets if k != a.ref]):
        if n in conf:
            print(f"\n--- ma trận nhầm lẫn {n} (hàng GT, cột dự đoán; số GT)\n" + conf[n].reindex(index=CLASSES, columns=CLASSES, fill_value=0).to_string())
    # (3) bootstrap ghép cặp
    if a.boot > 0 and a.ref in dets:
        rng = np.random.default_rng(0); D = {n: [] for n in dets if n != a.ref}
        print(f"\n=== (3) bootstrap {a.boot} lần theo ảnh, chênh mAP so với {a.ref}", flush=True)
        for b in range(a.boot):
            pk = rng.choice(imgs, len(imgs), replace=True); g = resample(gt, pk); m0 = mAP(resample(dets[a.ref], pk), g)
            for n in D:
                D[n].append(mAP(resample(dets[n], pk), g) - m0)
            if (b + 1) % 20 == 0:
                print(f"   {b + 1}/{a.boot}   ({(time.time() - t0) / 60:.1f} phút)", flush=True)
        for n, d in D.items():
            d = np.array(d); lo, hi = np.percentile(d, [2.5, 97.5])
            print(f"   {n} − {a.ref}: {R.loc[n, 'mAP'] - R.loc[a.ref, 'mAP']:+.4f} | CI95 [{lo:+.4f}, {hi:+.4f}] | P(>0) {(d > 0).mean():.2f}"
                  f"  -> {'CÓ ý nghĩa' if lo > 0 or hi < 0 else 'chưa có ý nghĩa'}", flush=True)
    R.to_csv(WORK / "t144_det_compare.csv")
    print(f"-> {WORK / 't144_det_compare.csv'}\n=== DONE t144 ({(time.time() - t0) / 60:.1f} phút)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", nargs="+", default=["top1:top1_raw.csv", "ft_base:ft_base_raw.csv", "ft_sord:ft_sord_raw.csv", "ft_orcu:ft_orcu_raw.csv"])
    ap.add_argument("--ref", default="ft_base"); ap.add_argument("--r", type=float, default=50.0, help="bán kính ghép tâm GT - dự đoán (px)")
    ap.add_argument("--boot", type=int, default=200)
    main(ap.parse_args())
