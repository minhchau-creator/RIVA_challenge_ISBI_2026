"""CONFUSION MATRIX val RIVA: so 2 file pred trên CÙNG tập tế bào (detection đã ghép GT, y_label >= 0), cùng chỉnh logit τ. Dự đoán = argmax 8 lớp.
Mặc định: v5 (MS_bg) vs v5 + head cây t90 flat_all (MS_bg_t90_flat_all), τ = 1. Test final không có nhãn nên chỉ tính được trên val.
Chạy:  python src/ablation_study/t91_confusion_compare.py [--a MS_bg --b MS_bg_t90_flat_all --tau 1]
Kết quả: <RIVA3_OUT>/t91_confusion/{<a>_vs_<b>.png, diff.png, per_class.csv, confusion_<a>.csv, confusion_<b>.csv}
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import OUT, CLASSES                                            # noqa: E402
from t51_submit import load_probs, adjust, class_prior                     # noqa: E402
from t78_confusion_la import confusion, stats, draw, N                     # noqa: E402


def val_cells(name, tau):
    base, P = load_probs([name]); m = ((base.split == "val") & (base.y_label >= 0)).to_numpy()
    b = base[m].reset_index(drop=True); P = adjust(P, tau, 0.0, None, class_prior())[m]
    return b.assign(pred=P.argmax(1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--a", default="MS_bg"); ap.add_argument("--b", default="MS_bg_t90_flat_all"); ap.add_argument("--tau", type=float, default=1.0)
    a = ap.parse_args(); d = OUT / ("t91_confusion" if a.tau == 1 else f"t91_confusion_tau{a.tau:g}"); d.mkdir(parents=True, exist_ok=True)
    A, B = val_cells(a.a, a.tau), val_cells(a.b, a.tau)
    key = ["image_filename", "x", "y"]; M = A[key + ["y_label", "pred"]].merge(B[key + ["pred"]], on=key, suffixes=("_a", "_b"))
    print(f"tế bào val: {a.a} {len(A)}, {a.b} {len(B)}, chung {len(M)}", flush=True)
    y = M.y_label.to_numpy().astype(int); Ca, Cb = confusion(y, M.pred_a.to_numpy()), confusion(y, M.pred_b.to_numpy()); rows = []
    for tag, C in ((a.a, Ca), (a.b, Cb)):
        pd.DataFrame(C, index=CLASSES, columns=CLASSES).to_csv(d / f"confusion_{tag}.csv")
    sa, sb = stats(Ca), stats(Cb)
    for k, c in enumerate(CLASSES):
        rows.append(dict(cls=c, n=int(Ca[k].sum()), recall_a=sa[3][k], recall_b=sb[3][k], d_recall=sb[3][k] - sa[3][k], precision_a=sa[2][k], precision_b=sb[2][k], f1_a=sa[4][k], f1_b=sb[4][k], d_f1=sb[4][k] - sa[4][k]))
    S = pd.DataFrame(rows); S.to_csv(d / f"per_class_{a.a}_vs_{a.b}.csv", index=False, float_format="%.4f")
    fig, axs = plt.subplots(1, 2, figsize=(22, 9.5))
    for ax, tag, C, s in ((axs[0], a.a, Ca, sa), (axs[1], a.b, Cb, sb)):
        im = draw(ax, C, f"{tag} · τ = {a.tau:g}\nacc {s[0]:.3f} · macro-F1 {s[1]:.3f}")
    fig.colorbar(im, ax=axs, fraction=0.02, label="Tỉ lệ theo hàng (recall trên đường chéo)"); fig.savefig(d / f"{a.a}_vs_{a.b}.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    R = Cb / np.maximum(Cb.sum(1, keepdims=True), 1) - Ca / np.maximum(Ca.sum(1, keepdims=True), 1); v = max(np.abs(R).max(), 0.05)
    fig, ax = plt.subplots(figsize=(11, 9.5)); im = ax.imshow(R, cmap="RdBu", vmin=-v, vmax=v)
    for i in range(N):
        for j in range(N):
            ax.text(j, i, f"{R[i, j]:+.0%}\n({Cb[i, j] - Ca[i, j]:+d})", ha="center", va="center", fontsize=9, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(N)); ax.set_xticklabels(CLASSES); ax.xaxis.tick_top(); ax.set_yticks(range(N)); ax.set_yticklabels([f"{c}  (n={n})" for c, n in zip(CLASSES, Ca.sum(1))])
    ax.set_title(f"Thay đổi tỉ lệ theo hàng: {a.b} − {a.a} (τ = {a.tau:g})\nđường chéo xanh = đúng nhiều hơn; ngoài chéo đỏ = bớt nhầm", fontsize=12, pad=40)
    fig.colorbar(im, ax=ax, fraction=0.04); fig.tight_layout(); fig.savefig(d / f"diff_{a.a}_vs_{a.b}.png", dpi=150); plt.close(fig)
    pd.set_option("display.width", 200)
    print(f"\n{a.a}: acc {sa[0]:.4f} macro-F1 {sa[1]:.4f} | {a.b}: acc {sb[0]:.4f} macro-F1 {sb[1]:.4f}")
    print("\nTỉ lệ dự đoán đúng (recall) từng nhãn:\n" + S.round(3).to_string(index=False))
    for tag, C in ((a.a, Ca), (a.b, Cb)):
        print(f"\nConfusion {tag} (hàng = nhãn thật, cột = dự đoán):\n" + pd.DataFrame(C, index=CLASSES, columns=CLASSES).to_string())
    print("\n->", d)
