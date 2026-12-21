"""T137 · CONFUSION MATRIX trên VAL SẠCH (detector top1 chưa thấy val): v5 (UNI2-h + LoRA) vs v6 (LightGBM 5 seed) — cùng nút top1, τ = 1 như bài nộp.
Hàng = MỌI tế bào GT val, cột = 8 lớp dự đoán (argmax) + cột "BỎ SÓT" (không nút nào ghép được, Hungarian ≤ 15 px).
T134 (chấm lại det) KHÔNG đổi xác suất lớp -> confusion của bản 0.19864 = confusion v6; T134 chỉ đổi THỨ HẠNG (mAP), không đổi argmax.
Chạy:  python -u src/stage3/t137_confusion_top1.py  [--preds MS_bgT1 MS_bgT1_t90_flat_allR_lgbmT1_mean] [--names v5 v6]
Kết quả: <RIVA3_OUT>/t137_confusion_top1/{confusion.png, diff.png, summary.csv, per_class.csv, confusion_*.csv}
"""
# THƯ VIỆN (vẽ confusion matrix trên val)
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ANN_DIR, CLASSES, OUT, to_label   # noqa: E402
from t51_submit import load_probs, adjust, class_prior   # noqa: E402

N = len(CLASSES); ABN = [CLASSES.index(c) for c in ("ASCUS", "LSIL", "HSIL", "ASCH", "SCC")]; BEN = [CLASSES.index(c) for c in ("NILM", "ENDO", "INFL")]


# Lập ma trận nhầm lẫn, có cột 'bỏ sót'.
def confusion(pred, gt, tau, r=15.0):
    base, P = load_probs([pred]); P = adjust(P, tau, 0.0, None, class_prior())
    v = (base.split == "val").to_numpy(); b, P = base[v].reset_index(drop=True), P[v]
    lab = to_label(b[["x", "y"]].to_numpy(float)); pa = P.argmax(1)
    C = np.zeros((N, N + 1), int); idx_img = b.groupby("image_filename").indices
    for n, g in gt.groupby("image_filename"):
        cls = g["class"].to_numpy(int)
        if n not in idx_img:
            np.add.at(C, (cls, N), 1); continue
        ii = idx_img[n]; d = cdist(lab[ii], g[["x", "y"]].to_numpy(float))
        i, j = linear_sum_assignment(np.where(d <= r, d, 1e6)); ok = d[i, j] <= r
        hit = np.zeros(len(g), bool); hit[j[ok]] = True
        np.add.at(C, (cls[j[ok]], pa[ii[i[ok]]]), 1); np.add.at(C, (cls[~hit], N), 1)
    return C


# Tính precision, recall từng lớp.
def stats(C):
    K = C[:, :N]; tp = np.diag(K).astype(float)
    pr = tp / np.maximum(K.sum(0), 1); rc = tp / np.maximum(K.sum(1), 1); f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return dict(acc=tp.sum() / K.sum(), mf1=f1.mean(), pr=pr, rc=rc, f1=f1, det_rec=K.sum(1) / np.maximum(C.sum(1), 1),
                abn_as_ben=K[np.ix_(ABN, BEN)].sum() / max(K[ABN].sum(), 1), ben_as_abn=K[np.ix_(BEN, ABN)].sum() / max(K[BEN].sum(), 1),
                grp_acc=(K[np.ix_(ABN, ABN)].sum() + K[np.ix_(BEN, BEN)].sum()) / K.sum())


# Vẽ ma trận.
def draw(ax, C, title):
    R = C / np.maximum(C.sum(1, keepdims=True), 1); im = ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
    for i in range(N):
        for j in range(N + 1):
            col = "white" if R[i, j] > 0.5 else "#222"
            ax.text(j, i - 0.13, f"{R[i, j]:.0%}", ha="center", va="center", fontsize=10.5, color=col, fontweight="bold" if i == j else "normal")
            ax.text(j, i + 0.22, f"({C[i, j]})", ha="center", va="center", fontsize=7.5, color=col)
    ax.axvline(N - 0.5, color="#c0392b", lw=1.5)
    ax.set_xticks(range(N + 1)); ax.set_xticklabels(CLASSES + ["BỎ SÓT"]); ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
    ax.set_yticks(range(N)); ax.set_yticklabels([f"{c}  (n={n})" for c, n in zip(CLASSES, C.sum(1))])
    ax.set_xlabel("Lớp dự đoán (argmax 8 lớp, τ = 1) · cột cuối = detector không bắt được"); ax.set_ylabel("Lớp thật (mọi tế bào GT val)")
    ax.set_title(title, fontsize=11.5, pad=42)
    return im


# Chương trình chính: so hai phiên bản.
def main(a):
    gt = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "class"]]
    d = OUT / a.out; d.mkdir(parents=True, exist_ok=True)
    Cs, Ss, rows, summ = [], [], [], []
    for nm, p in zip(a.names, a.preds):
        C = confusion(p, gt, a.tau); s = stats(C); Cs.append(C); Ss.append(s)
        pd.DataFrame(C, index=CLASSES, columns=CLASSES + ["BO_SOT"]).to_csv(d / f"confusion_{nm}.csv")
        summ.append(dict(model=nm, pred=p, recall_det=C[:, :N].sum() / C.sum(), acc=s["acc"], macro_F1=s["mf1"], acc_nhom_lanh_vs_batthuong=s["grp_acc"],
                         bat_thuong_thanh_lanh=s["abn_as_ben"], lanh_thanh_bat_thuong=s["ben_as_abn"]))
        for k, c in enumerate(CLASSES):
            rows.append(dict(model=nm, cls=c, n_gt=int(C[k].sum()), precision=s["pr"][k], recall=s["rc"][k], f1=s["f1"][k]))
        print(f"[t137] {nm}: acc {s['acc']:.3f} | macro-F1 {s['mf1']:.3f} | bất thường->lành {s['abn_as_ben']:.1%}", flush=True)
    fig, axs = plt.subplots(1, len(Cs), figsize=(12.5 * len(Cs), 10)); axs = np.atleast_1d(axs)
    assert len(a.names) == len(a.preds), "--names phải cùng số lượng với --preds"
    for ax, nm, C, s in zip(axs, a.names, Cs, Ss):
        im = draw(ax, C, f"{nm}\nacc {s['acc']:.3f} · macro-F1 {s['mf1']:.3f} · đúng nhóm lành/bất thường {s['grp_acc']:.3f} · bất thường → lành {s['abn_as_ben']:.1%}")
    fig.colorbar(im, ax=axs, fraction=0.015, label="Tỉ lệ theo hàng (trên mọi tế bào GT của lớp)")
    fig.suptitle(a.title, fontsize=13, y=1.02)
    fig.savefig(d / "confusion.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    if len(Cs) == 2:
        A, B = (C / np.maximum(C.sum(1, keepdims=True), 1) for C in Cs); R = B - A; v = max(np.abs(R).max(), 0.05)
        fig, ax = plt.subplots(figsize=(13, 10)); im = ax.imshow(R, cmap="RdBu", vmin=-v, vmax=v)
        for i in range(N):
            for j in range(N + 1):
                ax.text(j, i, f"{R[i, j]:+.0%}\n({Cs[1][i, j] - Cs[0][i, j]:+d})", ha="center", va="center", fontsize=9, fontweight="bold" if i == j else "normal")
        ax.axvline(N - 0.5, color="#222", lw=1.2); ax.set_xticks(range(N + 1)); ax.set_xticklabels(CLASSES + ["BỎ SÓT"]); ax.xaxis.tick_top()
        ax.set_yticks(range(N)); ax.set_yticklabels(CLASSES)
        ax.set_title(f"{a.names[1]} − {a.names[0]} (tỉ lệ theo hàng). Đường chéo xanh = đúng nhiều hơn; ngoài chéo đỏ = sai ít hơn", fontsize=12, pad=40)
        fig.colorbar(im, ax=ax, fraction=0.04); fig.tight_layout(); fig.savefig(d / "diff.png", dpi=140); plt.close(fig)
    pd.set_option("display.width", 250)
    S = pd.DataFrame(summ); S.to_csv(d / "summary.csv", index=False, float_format="%.4f")
    PC = pd.DataFrame(rows); PC.to_csv(d / "per_class.csv", index=False, float_format="%.4f")
    print("\n== TỔNG QUAN (val sạch)\n" + S.drop(columns="pred").round(3).to_string(index=False), flush=True)
    for col in ("recall", "precision", "f1"):
        print(f"\n== {col} từng lớp\n" + PC.pivot(index="cls", columns="model", values=col).reindex(CLASSES)[a.names].round(3).to_string(), flush=True)
    for nm, C in zip(a.names, Cs):
        print(f"\nConfusion {nm} (hàng = thật, cột = dự đoán, cuối = bỏ sót):\n" + pd.DataFrame(C, index=CLASSES, columns=CLASSES + ["BO_SOT"]).to_string(), flush=True)
    print(f"\n-> {d}\n=== DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", default=["MS_bgT1", "MS_bgT1_t90_flat_allR_lgbmT1_mean"])
    ap.add_argument("--names", nargs="+", default=["v5 (UNI2-h + LoRA)", "v6 (LightGBM 5 seed) = bản 0.19864"])
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--out", default="t137_confusion_top1")
    ap.add_argument("--title", default="Confusion matrix val RIVA SẠCH — detector top1 (Co-DETR ViT-L, đội jht010312), cùng nút, τ = 1. T134 không đổi xác suất lớp nên bản 0.19864 có confusion = v6")
    main(ap.parse_args())
