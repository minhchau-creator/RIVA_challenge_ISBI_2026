"""BLOCK 14 — Thí nghiệm: ngữ cảnh hàng xóm CÓ chứa thông tin về nhãn không?
Với mỗi tế bào có nhãn, đoán nhãn của nó chỉ bằng NHÃN THẬT của các tế bào có nhãn khác ở gần (không dùng ảnh, không học gì).
Đây là một 'oracle': lúc suy luận thật ta không có nhãn hàng xóm, nên chỉ dùng để đo xem ngữ cảnh gần có giá trị bao nhiêu.
So sánh với: (a) luôn đoán nhãn đông nhất, (b) đoán theo nhãn phổ biến nhất của cả ảnh (không kể chính nó).
Nếu có xác suất giai đoạn 1 (OOF) thì so thêm: giai đoạn 1 một mình, và giai đoạn 1 kết hợp nhãn hàng xóm.

Chạy:  python src/s14_neighbor_label_test.py
       (trên server, có thêm nodes.csv + stage1/oof_probs.csv thì tự so với giai đoạn 1)
Kết quả: in bảng + outputs/pipeline_ver1/s14_neighbor_label/results.csv
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

from config import WORK, OUT, NUM_CLASSES, ID2CLASS, load_annotations


def per_image_arrays(ann):
    return {f: (g[["x", "y"]].to_numpy(), g["class"].to_numpy(), g.index.to_numpy()) for f, g in ann.groupby("image_filename")}


def neighbor_counts(P, C, R=None, k=None):
    """counts[i, c] = số tế bào có nhãn c nằm trong bán kính R (hoặc k tế bào gần nhất) quanh tế bào i (không kể chính nó)."""
    n = len(P)
    D = np.linalg.norm(P[:, None] - P[None], axis=2); np.fill_diagonal(D, np.inf)
    if R is not None:
        M = D <= R
    else:
        M = np.zeros_like(D, bool)
        idx = np.argsort(D, axis=1)[:, :min(k, n - 1)]
        for i in range(n):
            M[i, idx[i]] = True
        M &= D <= 400                      # k hàng xóm nhưng không xa quá 400 px
    onehot = np.eye(NUM_CLASSES)[C]
    return M.astype(float) @ onehot


def metrics(y, p):
    rec = recall_score(y, p, average=None, labels=range(NUM_CLASSES), zero_division=0)
    return dict(acc=float((y == p).mean()), macro_f1=float(f1_score(y, p, average="macro", labels=sorted(set(y.tolist())), zero_division=0)), rec=rec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--radii", type=float, nargs="+", default=[50, 100, 150, 300])
    ap.add_argument("--nodes", default=str(WORK / "nodes.csv"))
    ap.add_argument("--oof", default=str(WORK / "stage1/oof_probs.csv"))
    a = ap.parse_args()
    ann = load_annotations().reset_index(drop=True)
    imgs = per_image_arrays(ann)
    glob_p = np.bincount(ann["class"], minlength=NUM_CLASSES) / len(ann)
    maj = int(glob_p.argmax())
    print(f"{len(ann)} tế bào có nhãn, {len(imgs)} ảnh | nhãn đông nhất: {ID2CLASS[maj]} ({100 * glob_p.max():.1f}%) | mức ngẫu nhiên theo phân bố: {100 * (glob_p ** 2).sum():.1f}%\n")

    rows, store = [], {}
    settings = [(f"bán kính {int(R)}px", dict(R=R)) for R in a.radii] + [("8 tế bào có nhãn gần nhất (<=400px)", dict(k=8)), ("3 tế bào có nhãn gần nhất (<=400px)", dict(k=3))]
    for name, kw in settings:
        Y, PN, PI, CNT, IDX = [], [], [], [], []
        for f, (P, C, idx) in imgs.items():
            if len(P) < 2:
                continue
            cnt = neighbor_counts(P, C, **kw)
            has = cnt.sum(1) > 0
            # nhãn phổ biến nhất của cả ảnh, không kể chính tế bào
            tot = np.bincount(C, minlength=NUM_CLASSES)[None] - np.eye(NUM_CLASSES)[C]
            Y.append(C[has]); PN.append(cnt[has].argmax(1)); PI.append(tot[has].argmax(1)); CNT.append(cnt[has]); IDX.append(idx[has])
        y, pn, pi_, cnt, idx = map(np.concatenate, (Y, PN, PI, CNT, IDX))
        store[name] = (y, cnt, idx)
        cov = len(y) / len(ann)
        m_nb, m_img = metrics(y, pn), metrics(y, pi_)
        acc_maj = float((y == maj).mean())
        rows.append(dict(cách=name, phủ=cov, n=len(y), acc_nhãn_hàng_xóm=m_nb["acc"], acc_nhãn_cả_ảnh=m_img["acc"], acc_luôn_đoán_đông_nhất=acc_maj,
                         f1_hàng_xóm=m_nb["macro_f1"], f1_cả_ảnh=m_img["macro_f1"]))
        print(f"[{name}] có >=1 hàng xóm có nhãn: {100 * cov:.1f}% tế bào (n={len(y)})")
        print(f"   độ chính xác: theo nhãn hàng xóm {100 * m_nb['acc']:.1f}% | theo nhãn cả ảnh {100 * m_img['acc']:.1f}% | luôn đoán {ID2CLASS[maj]} {100 * acc_maj:.1f}%")
        print(f"   macro-F1: hàng xóm {m_nb['macro_f1']:.3f} | cả ảnh {m_img['macro_f1']:.3f}")
        print("   recall theo nhãn (hàng xóm): " + ", ".join(f"{ID2CLASS[c]} {m_nb['rec'][c]:.2f}" for c in range(NUM_CLASSES)))
    d = OUT / "s14_neighbor_label"; d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / "results.csv", index=False)

    # ---- so với giai đoạn 1 (cần OOF trên server) ----
    try:
        nodes = pd.read_csv(a.nodes); oof = pd.read_csv(a.oof)
    except FileNotFoundError:
        print("\n(Không thấy nodes.csv / oof_probs.csv -> bỏ qua phần so với giai đoạn 1; chạy trên server để có.)")
        raise SystemExit
    # gắn xác suất OOF vào từng tế bào có nhãn qua (ảnh, toạ độ) của node khớp GT
    nd = nodes[(nodes.y_label >= 0)].merge(oof[["node_id"] + [f"p{c}" for c in range(NUM_CLASSES)]], on="node_id")
    print(f"\n=== SO VỚI GIAI ĐOẠN 1 (xác suất OOF; chỉ ảnh train, {len(nd)} tế bào có nhãn) ===")
    nd["key"] = nd.image_filename + "|" + nd.x.round(1).astype(str) + "|" + nd.y.round(1).astype(str)
    for name, kw in settings:
        rows2 = []
        for f, g in nd.groupby("image_filename"):
            if len(g) < 2: continue
            P, C = g[["x", "y"]].to_numpy(), g["y_label"].to_numpy()
            cnt = neighbor_counts(P, C, **kw); has = cnt.sum(1) > 0
            pr = g[[f"p{c}" for c in range(NUM_CLASSES)]].to_numpy()
            rows2.append((C[has], pr[has].argmax(1), cnt[has].argmax(1), (pr[has] * (cnt[has] + 1)).argmax(1)))
        if not rows2: continue
        y, s1, nb, fu = (np.concatenate(z) for z in zip(*rows2))
        ms1, mnb, mfu = metrics(y, s1), metrics(y, nb), metrics(y, fu)
        print(f"[{name}] n={len(y)} | macro-F1: giai đoạn 1 {ms1['macro_f1']:.3f} | nhãn hàng xóm {mnb['macro_f1']:.3f} | kết hợp (xác suất GĐ1 x (đếm nhãn hàng xóm + 1)) {mfu['macro_f1']:.3f}"
              f" || accuracy: {100 * ms1['acc']:.1f}% / {100 * mnb['acc']:.1f}% / {100 * mfu['acc']:.1f}%")
