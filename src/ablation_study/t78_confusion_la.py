"""CONFUSION MATRIX trên val: v5 (lớp nền, final 0.15901) vs v5 + chỉnh logit τ = 1 (final 0.16221).
Cùng một file pred (MS_bg), chỉ khác bước chỉnh logit sau train. Tế bào = detection đã ghép GT (y_label >= 0), dự đoán = argmax 8 lớp.
Chạy:  python src/ablation_study/t78_confusion_la.py --preds MS_bg
Kết quả: <RIVA3_OUT>/t78_confusion/{v5_tau0.png, v5_tau1.png, v5_tau0_vs_tau1.png, *.csv}
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import OUT, CLASSES                                            # noqa: E402
from t51_submit import load_probs, adjust, class_prior                     # noqa: E402

N = len(CLASSES)


def confusion(y, p):
    C = np.zeros((N, N), int)
    np.add.at(C, (y, p), 1)
    return C


def stats(C):
    tp = np.diag(C).astype(float)
    prec = tp / np.maximum(C.sum(0), 1); rec = tp / np.maximum(C.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return tp.sum() / C.sum(), f1.mean(), prec, rec, f1


def draw(ax, C, title):
    R = C / np.maximum(C.sum(1, keepdims=True), 1)
    im = ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
    for i in range(N):
        for j in range(N):
            col = "white" if R[i, j] > 0.5 else "#222"
            ax.text(j, i - 0.12, f"{R[i, j]:.0%}", ha="center", va="center", fontsize=11, color=col,
                    fontweight="bold" if i == j else "normal")
            ax.text(j, i + 0.22, f"({C[i, j]})", ha="center", va="center", fontsize=8, color=col)
    ax.set_xticks(range(N)); ax.set_xticklabels(CLASSES); ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
    ax.set_yticks(range(N)); ax.set_yticklabels([f"{c}  (n={n})" for c, n in zip(CLASSES, C.sum(1))])
    ax.set_xlabel("Nhãn dự đoán (argmax 8 lớp)"); ax.set_title(title, fontsize=12, pad=40)
    return im


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="MS_bg"); ap.add_argument("--tau", type=float, default=1.0)
    a = ap.parse_args()
    base, P = load_probs([a.preds])
    m = ((base.split == "val") & (base.y_label >= 0)).to_numpy()
    y = base.y_label.to_numpy()[m].astype(int)
    P0 = P[m]; P1 = adjust(P, a.tau, 0.0, None, class_prior())[m]
    d = OUT / "t78_confusion"; d.mkdir(parents=True, exist_ok=True)
    runs = [("tau0", f"v5 (lớp nền) · final 0,15901", P0), (f"tau{a.tau:g}", f"v5 + chỉnh logit τ = {a.tau:g} · final 0,16221", P1)]
    Cs, rows = {}, []
    for tag, title, PP in runs:
        C = confusion(y, PP.argmax(1)); Cs[tag] = C
        acc, mf1, pr, rc, f1 = stats(C)
        pd.DataFrame(C, index=CLASSES, columns=CLASSES).to_csv(d / f"v5_{tag}_confusion.csv")
        for k, c in enumerate(CLASSES):
            rows.append(dict(run=tag, cls=c, precision=pr[k], recall=rc[k], f1=f1[k]))
        full = f"Confusion matrix val RIVA: {title}\n{C.sum()} tế bào phát hiện đúng · acc {acc:.3f} · macro-F1 {mf1:.3f}"
        fig, ax = plt.subplots(figsize=(11, 9.5)); im = draw(ax, C, full)
        fig.colorbar(im, ax=ax, fraction=0.04, label="Tỉ lệ theo hàng (recall trên đường chéo)")
        fig.tight_layout(); fig.savefig(d / f"v5_{tag}.png", dpi=150); plt.close(fig)
        print(f"{tag}: acc {acc:.4f}  macro-F1 {mf1:.4f}", flush=True)
    fig, axs = plt.subplots(1, 2, figsize=(22, 9.5))
    for ax, (tag, title, _) in zip(axs, runs):
        acc, mf1, *_ = stats(Cs[tag]); im = draw(ax, Cs[tag], f"{title}\nacc {acc:.3f} · macro-F1 {mf1:.3f}")
    fig.colorbar(im, ax=axs, fraction=0.02, label="Tỉ lệ theo hàng")
    fig.savefig(d / "v5_tau0_vs_tau1.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    S = pd.DataFrame(rows).pivot(index="cls", columns="run").reindex(CLASSES)
    S.to_csv(d / "per_class.csv", float_format="%.4f")
    pd.set_option("display.width", 200); print(S.round(3).to_string())
    print("->", d)
