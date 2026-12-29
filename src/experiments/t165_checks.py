"""T165 · 2 phép kiểm tra RẺ (CPU) trước khi train LoRA đầu-cuối:
  oracle : TRẦN của phép ghép T160 trên val — thay ý kiến v5 bằng ý kiến "tốt hơn" trên các nút CÓ NHÃN:
           q_ρ = (1 − ρ)·p_v5 + ρ·onehot(nhãn đúng), ρ ∈ {0, .25, .5, 1}; nút nền giữ p_v5. ρ = 1 = bộ phân loại hoàn hảo.
           -> nếu ρ = 1 chỉ hơn D vài phần nghìn thì cải tiến bộ phân loại KHÔNG thể hiện qua T160 (phải đổi cách ghép).
  points : tập điểm Co-DETR top1 trên ảnh TRAIN (in-sample) so với VAL / FINAL — số điểm / ảnh, phân bố det, tỉ lệ trúng GT,
           tỉ lệ điểm nằm trên nhân CellposeSAM -> đo độ lệch "nhóm tham chiếu" nếu A tính từ các nút Co-DETR.
Chạy:  python -u src/experiments/t165_checks.py oracle | points
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

_S = Path(__file__).resolve().parents[1]
for _p in (_S, _S / "stage2", _S / "stage3", _S / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from config import WORK, OUT, ANN_DIR, images_of, to_geom, load_mask   # noqa: E402

COLS = ["image_filename", "x", "y", "width", "height", "conf", "class"]


def lgt(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p) - np.log1p(-p)


def oracle(a):
    from t51_submit import official_map, make_rows
    from t147_s1_diag import q_raw
    from t76_gnn_context import aligned, norm_logp
    K = pd.read_csv(WORK / "t76" / "ms_bgT1" / "keepers.csv"); Ke = K[K.split != "train"].reset_index(drop=True); splits = sorted(Ke.split.unique())
    Ls = lgt(q_raw(Ke, pd.read_csv(WORK / "raw_top1cls.csv"))); val = (Ke.split == "val").to_numpy()
    gt = pd.read_csv(ANN_DIR / "val.csv")[COLS[:5] + ["class"]]; gt = gt[gt.image_filename.isin(set(Ke.image_filename[val]))]
    rows = lambda L: make_rows(Ke[val].reset_index(drop=True).assign(det_score=1.0), 1 / (1 + np.exp(-L[val])), 8, 1.0, 100, 0.0, 8)
    mp = lambda L: official_map(rows(L)[COLS], gt)["map"]
    P5 = np.exp(norm_logp(aligned(a.base, Ke, splits))); P5 /= P5.sum(1, keepdims=True)
    Y = Ke.Y.to_numpy(); lab = val & (Y < P5.shape[1]); oh = np.zeros_like(P5); oh[np.where(lab)[0], Y[lab]] = 1.0
    m0 = mp(Ls); acc5 = (P5[lab].argmax(1) == Y[lab]).mean()
    print(f"[oracle] val {val.sum()} nút, {lab.sum()} nút có nhãn | acc argmax v5 trên nút có nhãn {acc5:.3f} | mốc D (w = 0) {m0:.4f}", flush=True)
    WS = [0.1, 0.2, 0.3, 0.5, 1.0, 2.0]; out = []
    print("   ρ     acc  | " + " | ".join(f"w {w:g}" for w in WS) + " | tốt nhất (− D)", flush=True)
    for rho in a.rhos:
        P = P5.copy(); P[lab] = (1 - rho) * P5[lab] + rho * oh[lab]
        lq = np.log(np.clip(P, 1e-4, 1)); lq -= lq.mean(1, keepdims=True)
        res = {w: mp(Ls + w * lq) for w in WS}; wb = max(res, key=res.get); acc = (P[lab].argmax(1) == Y[lab]).mean()
        out.append(dict(rho=rho, acc=acc, **{f"w{w:g}": v for w, v in res.items()}, best_w=wb, best=res[wb], gain=res[wb] - m0))
        print(f"   {rho:<5g} {acc:.3f} | " + " | ".join(f"{v:.4f}" for v in res.values()) + f" | w {wb:g}: {res[wb]:.4f} ({res[wb] - m0:+.4f})", flush=True)
    pd.DataFrame(out).to_csv(OUT / "t165_oracle.csv", index=False)
    print("Đọc: ρ = 1 là TRẦN (bộ phân loại hoàn hảo trên tế bào có nhãn). Thực tế v5 → v6 tương đương ρ nhỏ (~.1–.2).\n"
          "  trần − D < ~.02  -> cải tiến bộ phân loại gần như không thể hiện qua T160, phải đổi cách ghép (vd. ý kiến tác động cả thứ hạng tế bào / nền).\n"
          f"-> {OUT / 't165_oracle.csv'}\n=== DONE oracle", flush=True)


def points(a):
    from t161_e2e_model import boxes_to_points
    parts = []
    for f in ("top1_raw_train.csv", "top1_raw.csv"):
        if (WORK / f).exists():
            parts.append(pd.read_csv(WORK / f))
        else:
            print(f"!! thiếu {WORK / f}", flush=True)
    P, _ = boxes_to_points(pd.concat(parts, ignore_index=True), max_pts=500)
    sets = {"train": set(images_of("train")), "val": set(images_of("val")), "final": set(images_of("final"))}
    G = {}
    for sp in ("train", "val"):
        ann = pd.read_csv(ANN_DIR / f"{sp}.csv")
        G.update({n: to_geom(g[["x", "y"]].to_numpy(float)) for n, g in ann.groupby("image_filename")})
    rows = []
    for sp, names in sets.items():
        Q = P[P.image_filename.isin(names)]
        if not len(Q):
            print(f"   {sp}: không có điểm", flush=True); continue
        per = []
        for n, g in Q.groupby("image_filename"):
            g = g.sort_values("det_score", ascending=False); xy = g[["x", "y"]].to_numpy(float); det = g.det_score.to_numpy()
            try:
                lab = np.asarray(load_mask(n))
            except Exception:
                lab = None
            nuc = np.full(len(g), np.nan)
            if lab is not None and lab.ndim == 2:
                H, Wd = lab.shape; r = 6
                nuc = np.array([lab[max(int(y) - r, 0):min(int(y) + r + 1, H), max(int(x) - r, 0):min(int(x) + r + 1, Wd)].max() > 0 for x, y in xy], float)
            hit = np.full(len(g), np.nan); rec = np.nan; cerr = np.nan
            if n in G and sp != "final":
                d, _ = cKDTree(G[n]).query(xy); hit = (d <= 15).astype(float)
                dg, _ = cKDTree(xy).query(G[n]); rec = float((dg <= 15).mean()); cerr = float(np.median(dg[dg <= 15])) if (dg <= 15).any() else np.nan
            top = slice(0, 50)
            per.append(dict(n=len(g), n05=(det >= .05).sum(), n30=(det >= .3).sum(), det_med=np.median(det), det_top50=np.median(det[top]),
                            hit=np.nanmean(hit), hit_top50=np.nanmean(hit[top]), rec15=rec, cerr=cerr, nuc=np.nanmean(nuc), nuc_top50=np.nanmean(nuc[top])))
        d = pd.DataFrame(per); r = dict(split=sp, n_anh=len(d), diem_anh=d.n.mean(), diem_det05=d.n05.mean(), diem_det30=d.n30.mean(),
                                         det_trungvi=d.det_med.median(), det_top50=d.det_top50.median(), trung_GT=d.hit.mean(), trung_GT_top50=d.hit_top50.mean(),
                                         recall15=d.rec15.mean(), lech_tam_px=d.cerr.median(), tren_nhan=d.nuc.mean(), tren_nhan_top50=d.nuc_top50.mean())
        rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(OUT / "t165_points.csv", index=False); pd.set_option("display.width", 250)
    print(T.round(3).to_string(index=False), flush=True)
    print("Cột: diem_anh = số điểm Co-DETR / ảnh (sau gộp 8 px) | diem_detXX = số điểm có det ≥ XX | trung_GT = % điểm cách GT ≤ 15 px\n"
          "     recall15 = % GT có điểm ≤ 15 px | lech_tam_px = trung vị khoảng cách GT → điểm gần nhất | tren_nhan = % điểm có nhân CellposeSAM trong ±6 px\n"
          "Đọc: train (in-sample) khác val/final nhiều (số điểm, trung_GT, tren_nhan, lech_tam) -> nhóm tham chiếu A từ nút Co-DETR LỆCH train/test.\n"
          f"-> {OUT / 't165_points.csv'}\n=== DONE points", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("oracle"); o.add_argument("--base", default="MS_bgT1"); o.add_argument("--rhos", type=float, nargs="*", default=[0.0, 0.1, 0.25, 0.5, 1.0])
    sub.add_parser("points")
    a = ap.parse_args()
    {"oracle": oracle, "points": points}[a.cmd](a)
