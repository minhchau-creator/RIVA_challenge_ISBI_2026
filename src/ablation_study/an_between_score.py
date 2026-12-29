"""THỬ · điểm "lưng chừng" cho ASCUS / ASCH (ý từ tam giác xác suất + DUC/EDL: lớp mơ hồ = evidence MÂU THUẪN giữa 2 lớp láng giềng). CPU ~1 phút.
Quan sát (an_prob_triangle): tế bào ASCUS thật nằm GIỮA cạnh LSIL–INFL, ASCH thật nằm giữa HSIL–INFL; p(ASCUS), p(ASCH) thô ~0.
Ý tưởng: thay p(c) bằng điểm s(c) cộng thêm phần "lưng chừng" của 2 láng giềng (a, b):
   geo w : s = p_c^(1−w) · (√(p_a·p_b))^w          (w = 0 là p_c thô)
   add w : s = p_c + w · √(p_a·p_b)
   ud  w : s = p_c + w · m·H3       m = p_a+p_b+p_c, H3 = entropy chuẩn hoá trong 3 lớp (≈ U_data của DUC, giới hạn trong tam giác)
Đo AP mức nút (điểm · p_tb, mọi nút, KHÔNG det): OOF train (nếu có stage4/oof_t90_flat_allR_an.csv) và val nút Co-DETR (bỏ GT thêm vào).
Ghi pred cho t51 (chỉ đổi cột ASCUS/ASCH rồi chuẩn hoá lại): pred_<V6>_btw_<biến thể>.csv
Chạy:  python -u src/ablation_study/an_between_score.py      (sau khi source ~/riva_env.sh)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, CLASSES   # noqa: E402

K = len(CLASSES); V6 = "MS_bgC_t90_flat_allR_cw0"; V5 = "MS_bgC"
NB = {"ASCUS": ("LSIL", "INFL"), "ASCH": ("HSIL", "INFL")}
VARS = [("raw", 0)] + [("geo", w) for w in (0.25, 0.5, 0.75, 1.0)] + [("add", w) for w in (0.25, 0.5, 1.0, 2.0)] + [("ud", w) for w in (0.1, 0.25, 0.5, 1.0)]
BOTH = ("ASCUS", "ASCH")
WRITE = [("geo", 0.5, BOTH), ("add", 0.5, BOTH), ("ud", 0.25, BOTH), ("geo", 0.5, ("ASCH",)), ("ud", 0.5, ("ASCH",))]   # pred cho t51 (cố định trước)


def node_ap(score, pos):
    o = np.argsort(-score, kind="stable"); t = pos[o]; tp = np.cumsum(t)
    return float((tp / np.arange(1, len(t) + 1) * t).sum() / max(t.sum(), 1))


def auc(score, pos):
    from scipy.stats import rankdata
    n1, n0 = pos.sum(), (~pos).sum()
    return float((rankdata(score)[pos].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def score(P, c, kind, w):
    i = CLASSES.index(c); a, b = (CLASSES.index(x) for x in NB[c]); pc = P[:, i]; mid = np.sqrt(P[:, a] * P[:, b])
    if kind == "raw" or w == 0:
        return pc
    if kind == "geo":
        return np.clip(pc, 1e-12, None) ** (1 - w) * np.clip(mid, 1e-12, None) ** w
    if kind == "add":
        return pc + w * mid
    S = P[:, [i, a, b]]; m = S.sum(1); Q = S / np.clip(m[:, None], 1e-12, None); H = -(Q * np.log(np.clip(Q, 1e-12, 1))).sum(1) / np.log(3)
    return pc + w * m * H


def load_pred(n):
    d = pd.read_csv(WORK / "stage4" / f"pred_{n}.csv"); L = d[[f"logit_{c}" for c in range(K)]].to_numpy()
    P = np.exp(L - L.max(1, keepdims=True)); return d, P / P.sum(1, keepdims=True)


def evaluate(tag, P, ptb, y, fold=None):
    rows = []
    for c in NB:
        pos = y == CLASSES.index(c)
        for kind, w in VARS:
            s = score(P, c, kind, w) * ptb
            if fold is None:
                ap = node_ap(s, pos)
            else:
                ap = np.mean([node_ap(s[fold == g], pos[fold == g]) for g in np.unique(fold)])
            rows.append(dict(nguon=tag, lop=c, bien_the=f"{kind}{w:g}" if kind != "raw" else "raw", AP=ap, AUC=auc(s, pos), n_pos=int(pos.sum())))
    T = pd.DataFrame(rows); base = T[T.bien_the == "raw"].set_index("lop").AP; T["dAP"] = T.AP - T.lop.map(base)
    return T


def main():
    pd.set_option("display.width", 250); out = []
    f = WORK / "stage4" / "oof_t90_flat_allR_an.csv"
    if f.exists():
        O = pd.read_csv(f); y = O.Y.to_numpy(int); fold = O.fold.to_numpy()
        for t in ("v5", "v6"):
            J = O[[f"{t}_{c}" for c in range(K)]].to_numpy(); ptb = J.sum(1); P = J / np.clip(ptb[:, None], 1e-12, None)
            out.append(evaluate(f"OOF train {t} (TB fold)", P, ptb, y, fold)); print(f"[btw] OOF {t} xong ({len(O)} nút)", flush=True)
    else:
        print(f"[btw] không có {f.name} -> chỉ đo val (ASCUS/ASCH val ít, dao động lớn)", flush=True)
    for t, n in (("v5", V5), ("v6", V6)):
        fp = WORK / "stage4" / f"pred_{n}.csv"
        if not fp.exists():
            print(f"[btw] thiếu {fp.name}", flush=True); continue
        d, P = load_pred(n); m = ((d.split == "val") & ~d.source_gt.astype(bool)).to_numpy()
        out.append(evaluate(f"VAL Co-DETR {t}", P[m], d.plab.to_numpy()[m], d.y_label.to_numpy(int)[m])); print(f"[btw] val {t} xong ({m.sum()} nút det)", flush=True)
    T = pd.concat(out); W = T.pivot_table(index=["lop", "bien_the"], columns="nguon", values="dAP", sort=False)
    A = T[T.bien_the == "raw"].pivot_table(index="lop", columns="nguon", values="AP")
    print("\n== AP mức nút gốc (raw, p(c)·p_tb)\n" + A.round(4).to_string(), flush=True)
    print("\n== ΔAP so với raw (dương = điểm lưng chừng xếp hạng ASCUS/ASCH tốt hơn)\n" + W.round(4).to_string(), flush=True)
    print("\n== AUC\n" + T.pivot_table(index=["lop", "bien_the"], columns="nguon", values="AUC", sort=False).round(3).to_string(), flush=True)
    T.to_csv(WORK / "stage4" / "between_score_eval.csv", index=False, float_format="%.5f")
    # ghi pred cho t51: thay cột ASCUS/ASCH của v6 bằng điểm mới, giữ trung bình mỗi lớp như cũ, chuẩn hoá lại hàng
    d, P = load_pred(V6)
    for kind, w, cls in WRITE:
        Q = P.copy()
        for c in cls:
            i = CLASSES.index(c); s = score(P, c, kind, w); Q[:, i] = s * P[:, i].mean() / max(s.mean(), 1e-12)
        Q /= Q.sum(1, keepdims=True); q = d.copy(); q[[f"logit_{c}" for c in range(K)]] = np.log(np.clip(Q, 1e-12, 1))
        name = (f"{V6}_btw_{kind}{w:g}" + ("" if len(cls) > 1 else "_" + cls[0])).replace(".", "p"); q.to_csv(WORK / "stage4" / f"pred_{name}.csv", index=False, float_format="%.6f"); print(f"   -> pred_{name}.csv", flush=True)
    print("=== DONE", flush=True)


if __name__ == "__main__":
    main()
