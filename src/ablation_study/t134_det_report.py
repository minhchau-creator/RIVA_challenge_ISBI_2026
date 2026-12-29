"""T134 · BÁO CÁO PHÁT HIỆN CHI TIẾT (không phân lớp) cho các detector trên val (CPU ~2–3 phút).
Mỗi raw_<tên>.csv (image_filename, x, y, score; toạ độ hình học):
  (1) Tổng quan: điểm / ảnh, AP / AP50 / AP75 (bộ chấm chính thức, box 100, 100 điểm / ảnh), recall @5/10/15/33 px, sai số vị trí trung vị.
  (2) Từng lớp: recall @15 / @33, số GT sót @15, sai số vị trí trung vị (px) của GT bắt được.
  (3) Độ sạch theo top-k mỗi ảnh (k = 10/20/50/100): % điểm trúng GT (<= 15 px) và recall trong top-k -> detector xếp tế bào có nhãn lên đầu tốt đến đâu.
  (4) Điểm det: trung vị của điểm TRÚNG GT vs điểm RÁC; AUC tách trúng / rác bằng điểm det.
Ra: <OUT>/t134_det_report/{overview.csv, per_class.csv, topk.csv, recall_topk.png}
Chạy:  python -u src/ablation_study/t134_det_report.py --raws rtdetr_x_nbs16 codetr_val
CẢNH BÁO: Co-DETR (đội Kong) đã train cả trên val -> số của Co-DETR bị thổi phồng.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, ANN_DIR, CLASSES, to_geom, to_label   # noqa: E402
from t51_submit import official_map   # noqa: E402

KS = (10, 20, 50, 100)


def main(a):
    ann = pd.read_csv(ANN_DIR / "val.csv"); vimg = sorted(set(ann.image_filename)); gxy = to_geom(ann[["x", "y"]].to_numpy()); gc = ann["class"].to_numpy()
    g0 = ann[["image_filename", "x", "y", "width", "height"]].assign(**{"class": 0}); gidx = ann.groupby("image_filename").indices
    od = OUT / "t134_det_report"; od.mkdir(parents=True, exist_ok=True); ov, pc, tk, curves = [], [], [], {}
    for nm in a.raws:
        p = WORK / f"raw_{nm}.csv"
        if not p.exists():
            print(f"(không có {p.name})", flush=True); continue
        d = pd.read_csv(p); d = d[d.image_filename.isin(vimg)].sort_values(["image_filename", "score"], ascending=[True, False]).reset_index(drop=True)
        d["rank"] = d.groupby("image_filename").cumcount()
        dist = np.full(len(ann), np.inf); hit = np.zeros(len(d), bool); rank_hit = np.full(len(ann), np.inf)
        for f, idx in gidx.items():
            di = np.flatnonzero(d.image_filename.to_numpy() == f)
            if not len(di):
                continue
            t = d.iloc[di]; tree = cKDTree(t[["x", "y"]].to_numpy(float))
            dd, j = tree.query(gxy[idx]); dist[idx] = dd
            for gi, (r_, jj) in zip(idx, zip(dd, j)):                          # thứ hạng nhỏ nhất của điểm <= 15 px quanh GT
                nb = tree.query_ball_point(gxy[gi], 15)
                if nb:
                    rank_hit[gi] = t["rank"].to_numpy()[nb].min()
            hit[di] = cKDTree(gxy[idx]).query(t[["x", "y"]].to_numpy(float))[0] <= 15
        lab = to_label(d[["x", "y"]].to_numpy(float))
        pr = pd.DataFrame(dict(image_filename=d.image_filename, x=lab[:, 0], y=lab[:, 1], width=100.0, height=100.0, conf=d.score, **{"class": 0}))
        m = official_map(pr.groupby("image_filename").head(100), g0)
        ok = np.isfinite(dist) & (dist <= 15)
        auc = roc_auc_score(hit, d.score) if 0 < hit.mean() < 1 else np.nan
        ov.append(dict(detector=nm, diem_moi_anh=len(d) / len(vimg), AP=m["map"], AP50=m["map_50"], AP75=m["map_75"],
                       **{f"rec{r}": float(np.mean(dist <= r)) for r in (5, 10, 15, 33)}, sai_so_vi_tri_px=float(np.median(dist[ok])),
                       det_trung_vi_TRUNG=float(d.score[hit].median()), det_trung_vi_RAC=float(d.score[~hit].median()), AUC_det_trung_vs_rac=auc))
        for k, c in enumerate(CLASSES):
            s = gc == k
            pc.append(dict(detector=nm, lop=c, n_GT=int(s.sum()), rec15=float(np.mean(dist[s] <= 15)), rec33=float(np.mean(dist[s] <= 33)),
                           sot15=int((dist[s] > 15).sum()), sai_so_px=float(np.median(dist[s & ok])) if (s & ok).any() else np.nan,
                           **{f"rec15_top{K}": float(np.mean(rank_hit[s] < K)) for K in KS}))
        for K in KS:
            sub = d["rank"] < K
            tk.append(dict(detector=nm, top_k=K, pct_diem_trung_GT=float(hit[sub].mean()), recall15=float(np.mean(rank_hit < K))))
        curves[nm] = [float(np.mean(rank_hit < K)) for K in range(1, 101)]
        print(f"[t134] {nm}: AP {m['map']:.4f} | rec15 {ov[-1]['rec15']:.3f} | sai số vị trí {ov[-1]['sai_so_vi_tri_px']:.1f} px", flush=True)
    if not ov:
        raise SystemExit("[t134] không có file raw nào -> dừng")
    pd.set_option("display.width", 250)
    O, P, T = pd.DataFrame(ov), pd.DataFrame(pc), pd.DataFrame(tk)
    O.to_csv(od / "overview.csv", index=False, float_format="%.4f"); P.to_csv(od / "per_class.csv", index=False, float_format="%.4f"); T.to_csv(od / "topk.csv", index=False, float_format="%.4f")
    print("\n== (1) TỔNG QUAN\n" + O.round(4).to_string(index=False), flush=True)
    for col in ("rec15", "rec33", "sot15", "sai_so_px", "rec15_top20", "rec15_top50"):
        print(f"\n== (2) {col} TỪNG LỚP\n" + P.pivot(index="lop", columns="detector", values=col).reindex(CLASSES).round(3).to_string(), flush=True)
    print("\n== (3) TOP-K MỖI ẢNH: % điểm trúng GT / recall trong top-k\n" + T.pivot(index="top_k", columns="detector", values=["pct_diem_trung_GT", "recall15"]).round(3).to_string(), flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    for nm, cv in curves.items():
        ax.plot(range(1, 101), cv, lw=2, label=nm)
    ax.set_xlabel("top-k điểm mỗi ảnh (theo điểm det)"); ax.set_ylabel("recall @15 px"); ax.grid(alpha=.3); ax.legend()
    ax.set_title("Bao nhiêu tế bào có nhãn nằm trong top-k điểm det của mỗi ảnh (val)")
    fig.tight_layout(); fig.savefig(od / "recall_topk.png", dpi=130); plt.close(fig)
    print(f"\n-> {od}\n=== DONE T134", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--raws", nargs="+", default=["rtdetr_x_nbs16", "codetr_val"])
    main(ap.parse_args())
