"""T129 · CÂU HỎI CỦA THẦY: dùng CellposeSAM (nhân) để PHÁT HIỆN tế bào — thay RT-DETR, hoặc GỘP với RT-DETR để bắt được nhiều nhân nhất — có tốt hơn không?
(CPU ~2–3 phút, val sạch, KHÔNG phân lớp — đo đúng phần 'phát hiện'.)
Các bộ điểm: RT-DETR (raw_<--det>, 500 điểm/ảnh) · CellposeSAM (tâm mọi nhân trong nuclei.csv, lọc diện tích 'bình thường' tuỳ chọn)
· HỢP = RT-DETR + nhân CellposeSAM cách mọi điểm RT-DETR > --r px, với 3 cách chấm điểm cho nhân thêm vào:
  'cuối'  (thấp hơn mọi điểm RT-DETR -> chỉ lấp chỗ trống) · 'giữa' (= trung vị det của ảnh) · 'đầu' (cao hơn mọi điểm RT-DETR).
Báo: số điểm / ảnh, recall @15 / @33 px (mọi lớp + từng lớp), % điểm trúng GT (độ 'sạch'), AP không phân lớp (bộ chấm chính thức, box 100, 100 điểm / ảnh như t113),
và: trong các GT mà RT-DETR BỎ SÓT, bao nhiêu có nhân CellposeSAM <= 15 px (CellposeSAM cứu được bao nhiêu).
Chạy:  python -u src/ablation_study/t129_cellpose_union.py [--det rtdetr_x_nbs16] [--r 12]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, ANN_DIR, CLASSES, to_geom, to_label   # noqa: E402
from t51_submit import official_map                             # noqa: E402


def dists(pts, gts_xy, gts_img):
    """khoảng cách từ mỗi GT tới điểm gần nhất cùng ảnh."""
    d = np.full(len(gts_xy), np.inf); by = {f: g[["x", "y"]].to_numpy(float) for f, g in pts.groupby("image_filename")}
    for f in np.unique(gts_img):
        idx = np.flatnonzero(gts_img == f); t = by.get(f)
        if t is not None and len(t):
            d[idx] = cKDTree(t).query(gts_xy[idx])[0]
    return d


def clean(pts, gxy, gimg):
    """% điểm nằm <= 15 px quanh một GT (điểm 'trúng tế bào có nhãn')."""
    by = {f: gxy[gimg == f] for f in np.unique(gimg)}; hit = 0
    for f, g in pts.groupby("image_filename"):
        t = by.get(f)
        if t is not None and len(t):
            hit += int((cKDTree(t).query(g[["x", "y"]].to_numpy(float))[0] <= 15).sum())
    return hit / max(len(pts), 1)


def ap(pts, g0):
    lab = to_label(pts[["x", "y"]].to_numpy(float))
    pr = pd.DataFrame(dict(image_filename=pts.image_filename, x=lab[:, 0], y=lab[:, 1], width=100.0, height=100.0, conf=pts.score, **{"class": 0}))
    pr = pr.sort_values("conf", ascending=False).groupby("image_filename").head(100)
    m = official_map(pr, g0); return m["map"], m["map_50"]


def main(a):
    ann = pd.read_csv(ANN_DIR / "val.csv"); vimg = set(ann.image_filename); gxy = to_geom(ann[["x", "y"]].to_numpy()); gimg = ann.image_filename.to_numpy(); gc = ann["class"].to_numpy()
    g0 = ann[["image_filename", "x", "y", "width", "height"]].assign(**{"class": 0})
    det = pd.read_csv(WORK / f"raw_{a.det}.csv"); det = det[det.image_filename.isin(vimg)].reset_index(drop=True)
    if a.cand == "nuclei":
        LBL = "CellposeSAM"
        nuc = pd.read_csv(WORK / "nuclei.csv", usecols=["image_filename", "cx", "cy", "area"]); nuc = nuc.rename(columns={"cx": "x", "cy": "y"})
    else:                                                                      # bộ điểm khác, ví dụ SAM tự khoanh (t130: raw_sam_amg_nuc.csv)
        LBL = a.cand
        nuc = pd.read_csv(WORK / f"raw_{a.cand}.csv")
    nuc = nuc[nuc.image_filename.isin(vimg)]
    if a.area_filter and (WORK / "nuclei_area_range.json").exists():
        rg = json.loads((WORK / "nuclei_area_range.json").read_text()); nuc = nuc[(nuc.area >= rg["area_min"]) & (nuc.area <= rg["area_max"])]
    nuc = nuc.reset_index(drop=True); own = nuc["score"].to_numpy(float) if "score" in nuc else None; nuc["score"] = own if own is not None else 1.0
    n_img = len(vimg)
    print(f"[t129] val: {n_img} ảnh, {len(ann)} GT ({len(ann) / n_img:.1f} tế bào có nhãn / ảnh) | RT-DETR {len(det) / n_img:.0f} điểm / ảnh | "
          f"{LBL} {len(nuc) / n_img:.0f} điểm / ảnh{' (lọc diện tích)' if a.area_filter else ''}", flush=True)
    # hợp: nhân cách mọi điểm RT-DETR > r px
    add = []
    for f, g in nuc.groupby("image_filename"):
        t = det[det.image_filename == f][["x", "y"]].to_numpy(float); q = g[["x", "y"]].to_numpy(float)
        far = np.ones(len(g), bool) if not len(t) else cKDTree(t).query(q)[0] > a.r
        add.append(g[far])
    add = pd.concat(add, ignore_index=True); med = det.groupby("image_filename").score.median()
    unions = {}
    for mode in ("cuối", "giữa", "đầu"):
        u = add.copy()
        u["score"] = {"cuối": det.score.min() * 0.5, "đầu": 1.0 + 1e-3}.get(mode, 0.0) if mode != "giữa" else u.image_filename.map(med).fillna(det.score.median()).to_numpy()
        unions[mode] = pd.concat([det[["image_filename", "x", "y", "score"]], u[["image_filename", "x", "y", "score"]]], ignore_index=True)
    sets = {"RT-DETR": det, f"{LBL} (một mình)": nuc, **{f"HỢP, nhân thêm xếp {k}": v for k, v in unions.items()}}
    rows, D = [], {}
    for nm, p in sets.items():
        d = dists(p, gxy, gimg); D[nm] = d
        m, m50 = ap(p, g0) if (nm != f"{LBL} (một mình)" or own is not None) else (np.nan, np.nan)
        r = dict(bo_diem=nm, diem_moi_anh=len(p) / n_img, rec15=np.mean(d <= 15), rec33=np.mean(d <= 33), pct_diem_trung_GT=clean(p, gxy, gimg), AP_khongPL=m, AP50=m50)
        for c in CLASSES:
            k = gc == CLASSES.index(c); r[c] = np.mean(d[k] <= 15)
        rows.append(r); print(f"[t129] {nm}: rec15 {r['rec15']:.3f} | AP không phân lớp {m:.4f}", flush=True)
    pd.set_option("display.width", 250)
    T = pd.DataFrame(rows).set_index("bo_diem")
    print("\n== TỔNG QUAN (val, không phân lớp)\n" + T[["diem_moi_anh", "rec15", "rec33", "pct_diem_trung_GT", "AP_khongPL", "AP50"]].round(4).to_string(), flush=True)
    print("\n== RECALL @15 px TỪNG LỚP\n" + T[CLASSES].round(3).to_string(), flush=True)
    miss = D["RT-DETR"] > 15; dn = D[f"{LBL} (một mình)"]
    print(f"\n== GT RT-DETR BỎ SÓT (> 15 px): {miss.sum()} / {len(ann)}; trong đó có điểm {LBL} <= 15 px: {(miss & (dn <= 15)).sum()} ({np.mean(dn[miss] <= 15):.1%})", flush=True)
    for c in CLASSES:
        k = miss & (gc == CLASSES.index(c))
        if k.sum():
            print(f"   {c:5s}: sót {k.sum():3d}, {LBL} cứu được {(dn[k] <= 15).sum():3d}", flush=True)
    print(f"\n[t129] điểm {LBL} thêm vào hợp: {len(add) / n_img:.0f} / ảnh; trong đó trúng GT RT-DETR sót: {(miss & (D['HỢP, nhân thêm xếp cuối'] <= 15)).sum()} GT", flush=True)
    print("=== DONE", flush=True)


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser(); ap_.add_argument("--det", default="rtdetr_x_nbs16"); ap_.add_argument("--r", type=float, default=12.0)
    ap_.add_argument("--cand", default="nuclei", help="nuclei = nhân CellposeSAM; hoặc tên raw_<tên>.csv (ví dụ sam_amg_nuc từ t130)")
    ap_.add_argument("--area_filter", action="store_true", help="chỉ giữ nhân có diện tích trong khoảng 'bình thường' (phân vị 1–99 % nhân chứa GT train)")
    main(ap_.parse_args())
