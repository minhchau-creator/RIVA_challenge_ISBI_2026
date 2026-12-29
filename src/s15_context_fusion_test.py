"""BLOCK 15 — Thí nghiệm: gộp ngữ cảnh bằng XÁC SUẤT DỰ ĐOÁN của giai đoạn 1 (cái mà lúc suy luận thật ta có), và đồ thị nhiễu đến mức nào.
Với mỗi tế bào có nhãn (do detector tạo ra), lấy xác suất OOF giai đoạn 1 của nó p_i, rồi nhân với xác suất trung bình của các tế bào xung quanh:
   fused_i ∝ p_i * (ngữ cảnh_i + eps)
Ba kiểu ngữ cảnh (cùng bán kính R):
  (A) CHỈ các tế bào có nhãn khác (oracle chọn node: lúc suy luận thật không biết node nào có nhãn)  -> cận trên nếu đồ thị 'sạch'
  (B) TẤT CẢ node xung quanh, trọng số = det_score   -> giống thật nhất (đúng như đồ thị GNN đang dùng, trừ việc không học)
  (C) Node xung quanh có det_score cao (>= --score_thr), trọng số = 1
Nếu (A) tốt hơn giai đoạn 1 rõ rệt mà (B) thì không -> đồ thị đang bị nhiễu bởi các node không nhãn.
Chạy:  python src/s15_context_fusion_test.py            (cần node_feats của s08)
       python src/s15_context_fusion_test.py --feats node_feats_limit_ho   (thử nhỏ)
"""
import argparse
import glob
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from config import WORK, OUT, NUM_CLASSES


def evaluate(y, p):
    return float((y == p).mean()), float(f1_score(y, p, average="macro", labels=sorted(set(y.tolist())), zero_division=0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="node_feats")
    ap.add_argument("--radii", type=float, nargs="+", default=[60, 150, 300, 5000], help="5000 = cả ảnh")
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--score_thr", type=float, default=0.5)
    ap.add_argument("--include_holdout", action="store_true", help="mặc định chỉ ảnh train (xác suất OOF); thêm cờ này để gồm cả ảnh hold-out")
    a = ap.parse_args()

    files = sorted(glob.glob(str(WORK / a.feats / "*.npz")))
    res = {R: {k: ([], []) for k in ("alone", "A", "B", "C")} for R in a.radii}
    nimg = 0
    for fpath in files:
        z = np.load(fpath)
        if int(z["fold"]) < 0 and not a.include_holdout:
            continue
        y, src, ds, xy = z["y_label"], z["source"], z["det_score"], z["xy"]
        p = z["prob"][:, 0]                                    # (N, 8) xác suất OOF của giai đoạn 1 (biến thể 0)
        lab = np.where((y >= 0) & (src == 0))[0]
        if len(lab) < 1:
            continue
        nimg += 1
        D = np.linalg.norm(xy[lab][:, None] - xy[None], axis=2)
        D[np.arange(len(lab)), lab] = np.inf                   # bỏ chính nó
        is_lab = np.zeros(len(y), bool); is_lab[lab] = True
        for R in a.radii:
            near = D <= R
            w = {"A": near & is_lab[None], "B": near * ds[None], "C": near & (ds[None] >= a.score_thr)}
            for key, W in w.items():
                W = W.astype(float); s = W.sum(1)
                ok = s > 0
                if not ok.any():
                    continue
                ctx = (W @ p) / np.maximum(s, 1e-9)[:, None]
                fused = (p[lab] * (ctx + a.eps)).argmax(1)
                res[R][key][0].append(y[lab][ok]); res[R][key][1].append(fused[ok])
                if key == "A":                                  # 'alone' trên đúng tập tế bào có ngữ cảnh (A)
                    res[R]["alone"][0].append(y[lab][ok]); res[R]["alone"][1].append(p[lab][ok].argmax(1))
                # 'alone' riêng cho B và C để so cùng tập
                res[R].setdefault("alone_" + key, ([], []))
                res[R]["alone_" + key][0].append(y[lab][ok]); res[R]["alone_" + key][1].append(p[lab][ok].argmax(1))
    print(f"{nimg} ảnh (xác suất OOF của giai đoạn 1; ngữ cảnh gộp theo công thức fused ∝ p_i x (ngữ cảnh + {a.eps}))\n")
    rows = []
    names = {"A": "A) chỉ tế bào CÓ NHÃN xung quanh (oracle chọn node)", "B": "B) mọi node xung quanh, trọng số det_score (giống thật)", "C": f"C) node có det_score>={a.score_thr}"}
    for R in a.radii:
        print(f"=== bán kính {'cả ảnh' if R >= 5000 else int(R)}" + ("" if R >= 5000 else " px") + " ===")
        for key in ("A", "B", "C"):
            if not res[R][key][0]:
                continue
            y = np.concatenate(res[R][key][0]); f = np.concatenate(res[R][key][1])
            y0 = np.concatenate(res[R]["alone_" + key][0]); p0 = np.concatenate(res[R]["alone_" + key][1])
            a0, f0 = evaluate(y0, p0); a1, f1 = evaluate(y, f)
            print(f"  {names[key]}: n={len(y)} | giai đoạn 1 một mình: acc {100 * a0:.1f}%, macro-F1 {f0:.3f} | + ngữ cảnh: acc {100 * a1:.1f}%, macro-F1 {f1:.3f}  ({f1 - f0:+.3f})")
            rows.append(dict(R=R, ngữ_cảnh=key, n=len(y), f1_gd1=f0, f1_ngữ_cảnh=f1, acc_gd1=a0, acc_ngữ_cảnh=a1))
    d = OUT / "s15_context_fusion"; d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / "results.csv", index=False)
