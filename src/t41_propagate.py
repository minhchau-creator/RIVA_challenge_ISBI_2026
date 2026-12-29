"""TẦNG 4 · biến thể A (lan truyền nhãn, KHÔNG train) + mốc "không dùng đồ thị".
  p_mới(i) = (1 - β) · p(i) + β · trung bình p của cả ảnh   (trung bình có trọng số det_score, để detection rác ít ảnh hưởng)
β chọn trên val: macro-F1 cao nhất mà accuracy của tế bào khác số đông KHÔNG thấp hơn β = 0.
Nhiều biến thể lật/xoay (nếu t33 có lưu): trung bình xác suất (TTA).

Chạy:  python src/t41_propagate.py
Kết quả: <RIVA3_WORK>/stage4/pred_none.csv, pred_A.csv (val + test), <RIVA3_OUT>/t41_propagate/sweep.csv
"""
import argparse

import numpy as np
import pandas as pd

from config import OUT
from graph_data import load_graphs, write_preds, report


def probs_tta(g):
    p = np.exp(g["logit"]); p /= p.sum(2, keepdims=True)
    return p.mean(1), g["ord"].mean(1)                                    # (N, 8), (N,)


def propagate(g, beta):
    p, o = probs_tta(g)
    w = g["det"] / max(g["det"].sum(), 1e-6)
    ctx = (p * w[:, None]).sum(0, keepdims=True)
    return np.log((1 - beta) * p + beta * ctx + 1e-8), o


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--betas", type=float, nargs="+", default=[0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5])
    ap.add_argument("--beta", type=float, default=None, help="ép dùng β này thay vì quy tắc chọn tự động")
    ap.add_argument("--name", default="A")
    a = ap.parse_args()
    val = load_graphs({"val"}); rest = load_graphs({"test"})
    assert val, "chưa có node_feats của val (chạy t33)"
    rows = []
    for b in a.betas:
        L = [propagate(g, b)[0] for g in val]
        rows.append(dict(beta=b, **report(val, L, f"A β={b:.2f}")))
    sw = pd.DataFrame(rows)
    base = sw.loc[sw.beta == 0, "acc_minority"].iloc[0] if (sw.beta == 0).any() else -1
    ok = sw[sw.acc_minority >= base - 1e-9]
    best = float(ok.sort_values("macro_f1", ascending=False).beta.iloc[0]) if a.beta is None else a.beta
    print(f"-> chọn β = {best} (macro-F1 cao nhất, không giảm acc tế bào khác số đông so với β = 0)")
    d = OUT / "t41_propagate"; d.mkdir(parents=True, exist_ok=True); sw.to_csv(d / "sweep.csv", index=False)
    allg = val + rest
    for name, b in (("none", 0.0), (a.name, best)):
        res = [propagate(g, b) for g in allg]
        print("->", write_preds(allg, [r[0] for r in res], [r[1] for r in res], name))
