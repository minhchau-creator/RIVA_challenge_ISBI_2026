"""T112 · GT BỊ SÓT LÀ GÌ, VÌ SAO SÓT (CPU, chỉ phân tích). Sót = không có detection nào của file pred (500 / ảnh) trong 15 px.
(1) Mọi file raw_*.csv của RT-DETR trong <WORK>: số điểm / ảnh và RECALL theo lớp ở 15 / 33 px trên val (xem có lần chạy nào nhiều query hơn không).
(2) Mỗi GT bị sót: lớp, khoảng cách tới detection gần nhất, có nhân CellposeSAM trong 12 px không, số GT trong 40 px (độ dày), det_score nhỏ nhất của ảnh
    (ảnh có bị 'đầy' 500 điểm không), slide. Tóm tắt theo lớp.
(3) Gallery GT bị sót (SCC, ENDO, HSIL, ASCH) + GT cùng lớp được phát hiện để so -> <OUT>/t112_missed_gt/*.png
Chạy:  python -u src/ablation_study/t112_missed_gt.py [--preds MS_bg_t90_flat_allR_cw0]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import WORK, OUT, ANN_DIR, CLASSES, to_geom, slide_of   # noqa: E402
from t105_miss_check import gallery                                # noqa: E402


def recall_tab(det, ann, gxy):
    r = {}
    for c in range(len(CLASSES)):
        m = ann["class"].to_numpy() == c; d = np.full(m.sum(), np.inf); sub = ann[m]; xy = gxy[m]
        for k, (f, idx) in enumerate(pd.Series(np.arange(m.sum())).groupby(sub.image_filename.to_numpy()).indices.items()):
            t = det.get(f)
            if t is not None and len(t):
                d[idx] = cKDTree(t).query(xy[idx])[0]
        r[CLASSES[c]] = (np.mean(d <= 15), np.mean(d <= 33), int((d > 15).sum()))
    return r


def main(a):
    R = OUT / "t112_missed_gt"; R.mkdir(parents=True, exist_ok=True)
    ann = pd.read_csv(ANN_DIR / "val.csv"); gxy = to_geom(ann[["x", "y"]].to_numpy()); gc = ann["class"].to_numpy().astype(int); vimg = set(ann.image_filename)
    print("== (1) RECALL theo lớp của các file detection (val): recall@15 / recall@33 (số sót@15)", flush=True)
    srcs = {f"pred_{a.preds}": pd.read_csv(WORK / "stage4" / f"pred_{a.preds}.csv", usecols=["image_filename", "x", "y", "det_score", "source_gt"])}
    srcs[f"pred_{a.preds}"] = srcs[f"pred_{a.preds}"][~srcs[f"pred_{a.preds}"].source_gt.astype(bool)]
    for p in sorted(WORK.glob("raw_*.csv")):
        try:
            srcs[p.stem] = pd.read_csv(p)
        except Exception as e:
            print(f"   (bỏ {p.name}: {e})")
    rows = []
    for nm, d in srcs.items():
        d = d[d.image_filename.isin(vimg)]
        if not len(d):
            continue
        det = {f: g[["x", "y"]].to_numpy(float) for f, g in d.groupby("image_filename")}; rt = recall_tab(det, ann, gxy)
        rows.append(dict(nguon=nm, diem_moi_anh=len(d) / d.image_filename.nunique(), **{c: f"{v[0]:.3f}/{v[1]:.3f} ({v[2]})" for c, v in rt.items()}))
    pd.set_option("display.width", 260); print(pd.DataFrame(rows).set_index("nguon").to_string(), flush=True)
    # (2)
    P = srcs[f"pred_{a.preds}"]; P = P[P.image_filename.isin(vimg)]; det = {f: g[["x", "y"]].to_numpy(float) for f, g in P.groupby("image_filename")}
    mins = P.groupby("image_filename").det_score.min(); nimg = P.groupby("image_filename").size()
    nuc = pd.read_csv(WORK / "nuclei.csv", usecols=["image_filename", "cx", "cy"]); nuc = {f: g[["cx", "cy"]].to_numpy(float) for f, g in nuc[nuc.image_filename.isin(vimg)].groupby("image_filename")}
    dd, hn, crowd = np.full(len(ann), np.inf), np.zeros(len(ann), bool), np.zeros(len(ann), int)
    for f, idx in ann.groupby("image_filename").indices.items():
        if f in det:
            dd[idx] = cKDTree(det[f]).query(gxy[idx])[0]
        if f in nuc:
            hn[idx] = cKDTree(nuc[f]).query(gxy[idx])[0] <= 12
        crowd[idx] = [len(v) - 1 for v in cKDTree(gxy[idx]).query_ball_point(gxy[idx], 40)]
    ann = ann.assign(d_det=dd, co_nhan=hn, gt_trong_40px=crowd, slide=ann.image_filename.map(slide_of), det_min_anh=ann.image_filename.map(mins).to_numpy(), so_diem_anh=ann.image_filename.map(nimg).to_numpy())
    miss = ann.d_det > 15
    print(f"\n== (2) GT bị sót (không có detection trong 15 px): {miss.sum()} / {len(ann)}", flush=True)
    rows = []
    for c, nm in enumerate(CLASSES):
        m, h = miss & (gc == c), (~miss) & (gc == c)
        if m.sum() == 0:
            continue
        rows.append(dict(lop=nm, sot=int(m.sum()), tren_GT=int((gc == c).sum()), d_det_tv=np.median(ann.d_det[m]), sot_15_33px=int((m & (ann.d_det <= 33)).sum()),
                         co_nhan_sot=ann.co_nhan[m].mean(), co_nhan_duoc_phat_hien=ann.co_nhan[h].mean(), GT40_sot=ann.gt_trong_40px[m].mean(), GT40_phat_hien=ann.gt_trong_40px[h].mean(),
                         so_slide=ann.slide[m].nunique(), slide_nhieu_nhat=", ".join(f"{s} {v}" for s, v in ann.slide[m].value_counts().head(2).items())))
    print(pd.DataFrame(rows).set_index("lop").round(2).to_string(), flush=True)
    print(f"   ảnh có GT sót: det_score nhỏ nhất của ảnh trung vị {np.median(ann.det_min_anh[miss]):.4f} (mọi ảnh {np.median(mins):.4f}); số điểm / ảnh {np.median(ann.so_diem_anh[miss]):.0f}", flush=True)
    ann[miss].to_csv(R / "missed.csv", index=False, float_format="%.3f")
    # (3)
    for nm in ("SCC", "ENDO", "HSIL", "ASCH"):
        c = CLASSES.index(nm); m = ann[miss & (gc == c)].assign(x=gxy[(miss & (gc == c)).to_numpy(), 0], y=gxy[(miss & (gc == c)).to_numpy(), 1], score=lambda t: t.d_det.clip(upper=99) / 100)
        h = ann[(~miss) & (gc == c)].sample(frac=1, random_state=0).head(40); h = h.assign(x=gxy[h.index, 0], y=gxy[h.index, 1], score=h.d_det / 100)
        if len(m):
            gallery(m, R / f"{nm}_sot.png", f"{nm}: {len(m)} GT bi sot (so = khoang cach toi detection gan nhat / 100)")
            gallery(h, R / f"{nm}_duoc_phat_hien.png", f"{nm}: GT duoc phat hien (de so sanh)")
    print("->", R, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--preds", default="MS_bg_t90_flat_allR_cw0")
    main(ap.parse_args())
