"""THỬ · cách gộp điểm det của Co-DETR (CPU ~3 phút, không cần GPU / UNI2, không train lại).
Hiện tại (codetr_points.py): cụm box mọi lớp có tâm <= 8 px, det = conf LỚN NHẤT. Co-DINO chấm sigmoid RIÊNG từng lớp -> tế bào mô hình phân vân
giữa nhiều lớp (LSIL / ASCUS / INFL ...) bị chia điểm, max đánh giá thấp nó. Biến thể (vẫn KHÔNG dùng lớp của Co-DINO, chỉ 'có phải tế bào được gán nhãn'):
  max   : như cũ (kiểm tra: phải khớp det_score trong file pred)
  nor   : noisy-OR = 1 − Π(1 − conf) mọi box trong cụm  (= P(được gán nhãn ở ÍT NHẤT 1 lớp))
  nor3  : noisy-OR của 3 box conf cao nhất (bớt nhiễu từ nhiều box điểm thấp)
  geo   : sqrt(max · nor)
Vị trí cụm giữ y hệt -> chỉ thay cột det_score trong pred v6 (MS_bgC_t90_flat_allR_cw0) -> ghi pred_<...>_det<v>.csv cho t51.
Chạy:  bash -c "source configs/riva_env.sh && python -u src/ablation_study/exp_det_agg.py"
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, to_geom   # noqa: E402

PRED = "MS_bgC_t90_flat_allR_cw0"


def main():
    fs = [WORK / "codetr_raw.csv"] if (WORK / "codetr_raw.csv").exists() else sorted(WORK.glob("codetr_raw*.csv"))
    assert fs, f"không thấy codetr_raw*.csv trong {WORK}"
    d = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates().reset_index(drop=True); d = d[d["class"] < 8]
    print(f"[agg] {[f.name for f in fs]} -> {len(d)} box, {d.image_filename.nunique()} ảnh", flush=True)
    rows = []
    for f, g in d.groupby("image_filename"):
        g = g.sort_values("conf", ascending=False); xy = g[["x", "y"]].to_numpy(float); s = g.conf.to_numpy(float)
        tr = cKDTree(xy); alive = np.ones(len(g), bool)
        for i in range(len(g)):
            if not alive[i]:
                continue
            nb = [j for j in tr.query_ball_point(xy[i], 8.0) if alive[j]]; alive[nb] = False; w = s[nb]; ws = np.sort(w)[::-1]
            rows.append((f, *(w @ xy[nb] / w.sum()), s[i], 1 - np.prod(1 - w), 1 - np.prod(1 - ws[:3]), len(nb)))
    C = pd.DataFrame(rows, columns=["image_filename", "x", "y", "max", "nor", "nor3", "n_box"]); g = to_geom(C[["x", "y"]].to_numpy()); C["x"], C["y"] = g[:, 0], g[:, 1]
    C["geo"] = np.sqrt(C["max"] * C["nor"])
    P = pd.read_csv(WORK / "stage4" / f"pred_{PRED}.csv"); det = ~P.source_gt.astype(bool).to_numpy(); idx = np.full(len(P), -1)
    byc = {f: g for f, g in C.groupby("image_filename")}
    for f, ii in P.groupby("image_filename").indices.items():
        if f in byc:
            dist, j = cKDTree(byc[f][["x", "y"]].to_numpy()).query(P.loc[ii, ["x", "y"]].to_numpy(float))
            ok = dist < 0.05; idx[ii[ok]] = byc[f].index.to_numpy()[j[ok]]
    m = det & (idx >= 0)
    print(f"[agg] ghép {m.sum()} / {det.sum()} detection trong pred | lệch |max − det_score| lớn nhất {np.abs(C['max'].to_numpy()[idx[m]] - P.det_score.to_numpy()[m]).max():.2e}", flush=True)
    print(f"[agg] số box / cụm: trung vị {C.n_box.median():.0f}, TB {C.n_box.mean():.1f} | trung vị det: max {C['max'].median():.4f}, nor {C.nor.median():.4f}", flush=True)
    if m.mean() < det.mean() * 0.98:
        print("[agg] CẢNH BÁO: ghép < 98% -> kiểm tra codetr_raw có đúng là file đã tạo nodes_codetr không", flush=True)
    for v in ("max", "nor", "nor3", "geo"):
        Q = P.copy(); q = Q.det_score.to_numpy().copy(); q[m] = C[v].to_numpy()[idx[m]]; Q["det_score"] = q
        Q.to_csv(WORK / "stage4" / f"pred_{PRED}_det{v}.csv", index=False, float_format="%.6f")
        sp = Q[m].copy()
        print(f"[agg] {v}: Spearman với max = {sp.det_score.rank().corr(pd.Series(C['max'].to_numpy()[idx[m]], index=sp.index).rank()):.3f} -> pred_{PRED}_det{v}.csv", flush=True)
    print("=== DONE", flush=True)


if __name__ == "__main__":
    main()
