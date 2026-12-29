"""PHÂN TÍCH · các detection NỀN xếp hạng cao là gì? (CPU ~3 phút, v5 OOF trên nút RT-DETR ảnh train)
Để giống Co-DETR (~93 điểm / ảnh), chỉ giữ TOP 100 detection theo det mỗi ảnh. Điểm lớp c như stage 3: det^1.25 · p(c | tế bào) · p_tb.
Mỗi detection nền (không ghép được GT) được xếp vào 1 loại theo khoảng cách d tới GT gần nhất (mọi lớp) + có nhân CellposeSAM trong 10 px không:
  trung_GT   d <= 15 px : GT đã bị detection khác ghép -> detection TRÙNG cùng tế bào
  lech       15-40 px   : cùng tế bào / cụm nhưng lệch tâm
  ke_GT      40-100 px, có nhân : tế bào thật sát tế bào được gán (cùng cụm) mà bác sĩ không gán
  xa_GT      > 100 px,  có nhân : tế bào thật xa mọi tế bào được gán
  khong_nhan > 40 px, không có nhân : rác / nền / tế bào không thấy nhân
1) Trong các âm tính xếp TRÊN trung vị dương tính của lớp c: % từng loại + AP tăng nếu xoá loại đó (oracle).
2) Thứ hạng TRONG ẢNH: % dương tính nằm trong top-k của ảnh mình; và thử phạt thứ hạng trong ảnh s' = s − λ·log(hạng) (λ = 0 là hiện tại).
Chạy:  bash -c "source configs/riva_env.sh && python -u src/ablation_study/an_bg_top.py"
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, CLASSES, load_annotations, to_geom   # noqa: E402

TYPES = ("trung_GT", "lech", "ke_GT", "xa_GT", "khong_nhan")


def ap(score, pos):
    o = np.argsort(-score, kind="stable"); t = pos[o]; tp = np.cumsum(t); prec = tp / np.arange(1, len(t) + 1)
    return float((prec * t).sum() / max(t.sum(), 1))


def main():
    P = pd.read_csv(WORK / "stage4" / "pred_MS_bg_oofall.csv")
    if "source_gt" in P:
        P = P[~P.source_gt.astype(bool)]
    P = P[P.split == "train"].copy()
    P = P.sort_values(["image_filename", "det_score"], ascending=[True, False]).groupby("image_filename").head(100).reset_index(drop=True)
    y = P.y_label.to_numpy().astype(int); img = P.image_filename.to_numpy(); xy = P[["x", "y"]].to_numpy(float)
    ann = load_annotations(); ann = ann[ann.split == "train"]; G = dict(tuple(ann.groupby("image_filename")))
    nuc = pd.read_csv(WORK / "nuclei.csv"); N = dict(tuple(nuc.groupby("image_filename")))
    dgt = np.full(len(P), np.inf); has_nuc = np.zeros(len(P), bool)
    for f, ii in P.groupby("image_filename").indices.items():
        if f in G:
            dgt[ii] = cKDTree(to_geom(G[f][["x", "y"]].to_numpy())).query(xy[ii])[0]
        if f in N:
            has_nuc[ii] = cKDTree(N[f][["cx", "cy"]].to_numpy(float)).query(xy[ii])[0] <= 10
    bg = y < 0
    typ = np.full(len(P), "", object)
    typ[bg & (dgt <= 15)] = "trung_GT"; typ[bg & (dgt > 15) & (dgt <= 40)] = "lech"
    typ[bg & (dgt > 40) & (dgt <= 100) & has_nuc] = "ke_GT"; typ[bg & (dgt > 100) & has_nuc] = "xa_GT"; typ[bg & (dgt > 40) & ~has_nuc] = "khong_nhan"
    print(f"[bg] {len(P)} detection (top 100 / ảnh, {P.image_filename.nunique()} ảnh) | nền {bg.mean():.1%} | GT tìm được trong top 100: {(~bg).sum()} / {len(ann)}", flush=True)
    print("     nền theo loại: " + ", ".join(f"{t} {np.mean(typ[bg] == t):.1%}" for t in TYPES), flush=True)
    ptb = np.clip(P.plab.to_numpy(float), 1e-6, 1); ld = 1.25 * np.log(np.clip(P.det_score.to_numpy(float), 1e-6, 1))
    LP = P[[f"logit_{c}" for c in range(len(CLASSES))]].to_numpy(float)
    rows, rank_rows = [], []
    for c, name in enumerate(CLASSES):
        pos = y == c
        if pos.sum() < 20:
            continue
        s = ld + LP[:, c] + np.log(ptb); r = dict(lop=name, n_duong=int(pos.sum()), AP=ap(s, pos))
        above = ~pos & (s > np.median(s[pos]))
        for t in TYPES:
            m = typ == t; r[f"%{t}"] = 100 * (above & m).sum() / max(above.sum(), 1); r[f"+{t}"] = ap(s[~m], pos[~m]) - r["AP"]
        r["%te_bao_khac_lop"] = 100 * (above & ~bg).sum() / max(above.sum(), 1); rows.append(r)
        rk = pd.Series(-s).groupby(img).rank(method="first").to_numpy()        # hạng trong ảnh (1 = cao nhất)
        rr = dict(lop=name, **{f"duong_top{k}_anh": float(np.mean(rk[pos] <= k)) for k in (5, 10, 20)})
        for lam in (0.25, 0.5, 1.0):
            rr[f"ΔAP_λ{lam}"] = ap(s - lam * np.log(rk), pos) - r["AP"]
        rank_rows.append(rr)
    A = pd.DataFrame(rows); R = pd.DataFrame(rank_rows); pd.set_option("display.width", 260)
    print("\n== 1) Âm tính xếp TRÊN trung vị dương tính: % theo loại (cột %) và AP tăng nếu xoá loại đó (cột +)\n"
          + A[["lop", "n_duong", "AP"] + [f"%{t}" for t in TYPES] + ["%te_bao_khac_lop"] + [f"+{t}" for t in TYPES]].round(3).to_string(index=False), flush=True)
    print("   trung bình: AP %.3f | " % A.AP.mean() + " | ".join(f"+{t} {A[f'+{t}'].mean():+.3f}" for t in TYPES), flush=True)
    print("\n== 2) Thứ hạng trong ảnh: % dương tính nằm trong top-k của ảnh mình; ΔAP khi phạt s' = s − λ·log(hạng trong ảnh)\n" + R.round(3).to_string(index=False), flush=True)
    print("   ΔAP trung bình: " + " | ".join(f"λ {l}: {R[f'ΔAP_λ{l}'].mean():+.4f}" for l in (0.25, 0.5, 1.0)), flush=True)
    od = OUT / "an_infl"; od.mkdir(parents=True, exist_ok=True); A.to_csv(od / "bg_top.csv", index=False, float_format="%.4f"); R.to_csv(od / "bg_rank.csv", index=False, float_format="%.4f")
    print(f"-> {od}\n=== DONE", flush=True)


if __name__ == "__main__":
    main()
