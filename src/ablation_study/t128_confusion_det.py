"""T128 · CONFUSION MATRIX + SỐ ĐỊNH LƯỢNG: RT-DETR vs Co-DETR (cùng phân loại v5 -> v6, τ = 1 như bài nộp), val RIVA. CPU ~2–4 phút.
Hàng = MỌI tế bào GT của val (kể cả tế bào detector bỏ sót), cột = 8 lớp dự đoán (argmax) + cột "BỎ SÓT" (không detection nào ghép được GT).
-> so được cả PHÂN LOẠI (đường chéo) lẫn RECALL detector (cột bỏ sót) trên cùng một hình.
Số định lượng: acc / macro-F1 trên tế bào đã ghép, recall detector từng lớp, precision / recall / F1 phân loại từng lớp,
AP từng lớp + mAP / mAP50 / mAP75 (hậu xử lý v6; RT-DETR thêm v8), số detection / ảnh, tỉ lệ detection ghép GT.
CẢNH BÁO: Co-DETR (đội Kong) đã train cả trên val -> mọi số val của Co-DETR bị thổi phồng; so sánh sạch = final Kaggle.
Chạy:  python -u src/ablation_study/t128_confusion_det.py
Kết quả: <RIVA3_OUT>/t128_confusion_det/{confusion_rtdetr_vs_codetr.png, diff.png, per_class.csv, summary.csv, confusion_*.csv}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ANN_DIR, CLASSES, OUT   # noqa: E402
from t51_submit import load_probs, adjust, class_prior, official_map   # noqa: E402
from t92_class_ap import class_ap   # noqa: E402
from t126_contrib import rows_of, vec, V8A, V8G   # noqa: E402

N = len(CLASSES); ABN = [3, 4, 5, 6, 7]
RUNS = [("RT-DETR + v5 -> v6", "MS_bg_t90_flat_allR_cw0", "final 0.17553 (hậu xử lý v6) · 0.17762 (v8)"),
        ("Co-DETR + v5 -> v6", "MS_bgC_t90_flat_allR_cw0", "final 0.18623 (hậu xử lý v6)")]
FINAL = {"RT-DETR + v5 -> v6 · hậu xử lý v6": 0.17553, "RT-DETR + v5 -> v6 · hậu xử lý v8": 0.17762, "Co-DETR + v5 -> v6 · hậu xử lý v6": 0.18623}


def run(pred, gts):
    base, P = load_probs([pred]); P = adjust(P, 1.0, 0.0, None, class_prior()); v = (base.split == "val").to_numpy()
    b, P = base[v].reset_index(drop=True), P[v]; m = (b.y_label >= 0).to_numpy()
    y, p = b.y_label.to_numpy()[m].astype(int), P[m].argmax(1)
    C = np.zeros((N, N + 1), int); np.add.at(C, (y, p), 1)
    C[:, N] = np.maximum(gts["class"].value_counts().reindex(range(N), fill_value=0).to_numpy() - C[:, :N].sum(1), 0)
    info = dict(det_per_img=len(b) / b.image_filename.nunique(), det_matched=m.mean(), n_det=len(b))
    return C, info


def stats(C):
    K = C[:, :N]; tp = np.diag(K).astype(float)
    pr = tp / np.maximum(K.sum(0), 1); rc = tp / np.maximum(K.sum(1), 1); f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    det_rec = K.sum(1) / np.maximum(C.sum(1), 1); e2e = tp / np.maximum(C.sum(1), 1)
    miss_abn = (K[np.ix_(ABN, [0, 1, 2])].sum()) / max(K[ABN].sum(), 1)
    return dict(acc=tp.sum() / K.sum(), mf1=f1.mean(), pr=pr, rc=rc, f1=f1, det_rec=det_rec, e2e=e2e, abn_as_benign=miss_abn)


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
    ax.set_xlabel("Nhãn dự đoán (argmax 8 lớp, τ = 1) · cột cuối = detector không bắt được"); ax.set_ylabel("Nhãn thật (mọi tế bào GT val)")
    ax.set_title(title, fontsize=11.5, pad=42)
    return im


def main():
    gts = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]
    d = OUT / "t128_confusion_det"; d.mkdir(parents=True, exist_ok=True)
    Cs, Ss, rows, summ = {}, {}, [], []
    for lab, pred, fin in RUNS:
        C, info = run(pred, gts); s = stats(C); Cs[lab], Ss[lab] = C, s
        pd.DataFrame(C, index=CLASSES, columns=CLASSES + ["BO_SOT"]).to_csv(d / f"confusion_{pred}.csv")
        for k, c in enumerate(CLASSES):
            rows.append(dict(model=lab, cls=c, n_gt=int(C[k].sum()), det_recall=s["det_rec"][k], cls_precision=s["pr"][k], cls_recall=s["rc"][k], cls_f1=s["f1"][k], e2e_recall=s["e2e"][k]))
        summ.append(dict(model=lab, det_per_img=info["det_per_img"], det_ghep_GT=info["det_matched"], det_recall=C[:, :N].sum() / C.sum(),
                         acc=s["acc"], macro_F1=s["mf1"], bat_thuong_thanh_lanh=s["abn_as_benign"], final=fin))
    # AP từng lớp + mAP (hậu xử lý như bài nộp)
    aps, maps = {}, []
    for lab, f in (("RT-DETR + v5 -> v6 · hậu xử lý v6", lambda: rows_of(RUNS[0][1])),
                   ("RT-DETR + v5 -> v6 · hậu xử lý v8", lambda: rows_of(RUNS[0][1], merge=20, alpha=vec(1.25, V8A), gamma=vec(1.0, V8G))),
                   ("Co-DETR + v5 -> v6 · hậu xử lý v6", lambda: rows_of(RUNS[1][1]))):
        df = f(); r = official_map(df, gts); aps[lab] = {c: (x if x >= 0 else np.nan) for c, x in class_ap(df, gts).items()}
        maps.append(dict(cau_hinh=lab, val_mAP=r["map"], val_mAP50=r["map_50"], val_mAP75=r["map_75"], FINAL_kaggle=FINAL[lab]))
        print(f"[t128] {lab}: val mAP {r['map']:.4f}", flush=True)
    # hình
    fig, axs = plt.subplots(1, 2, figsize=(25, 10))
    for ax, (lab, _, fin) in zip(axs, RUNS):
        s = Ss[lab]; C = Cs[lab]
        im = draw(ax, C, f"{lab}  ({fin})\nrecall detector {C[:, :N].sum() / C.sum():.3f} · acc phân loại {s['acc']:.3f} · macro-F1 {s['mf1']:.3f} · bất thường -> lành {s['abn_as_benign']:.1%}")
    fig.colorbar(im, ax=axs, fraction=0.015, label="Tỉ lệ theo hàng (trên MỌI tế bào GT của lớp)")
    fig.suptitle("Confusion matrix val RIVA: RT-DETR vs Co-DETR (cùng phân loại v5 -> v6). Lưu ý: Co-DETR đã thấy val khi train -> số Co-DETR bị thổi phồng", fontsize=13, y=1.02)
    fig.savefig(d / "confusion_rtdetr_vs_codetr.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    A, B = (Cs[r[0]] / np.maximum(Cs[r[0]].sum(1, keepdims=True), 1) for r in RUNS); R = B - A; v = max(np.abs(R).max(), 0.05)
    fig, ax = plt.subplots(figsize=(13, 10)); im = ax.imshow(R, cmap="RdBu", vmin=-v, vmax=v)
    for i in range(N):
        for j in range(N + 1):
            ax.text(j, i, f"{R[i, j]:+.0%}\n({Cs[RUNS[1][0]][i, j] - Cs[RUNS[0][0]][i, j]:+d})", ha="center", va="center", fontsize=9, fontweight="bold" if i == j else "normal")
    ax.axvline(N - 0.5, color="#222", lw=1.2); ax.set_xticks(range(N + 1)); ax.set_xticklabels(CLASSES + ["BỎ SÓT"]); ax.xaxis.tick_top()
    ax.set_yticks(range(N)); ax.set_yticklabels(CLASSES)
    ax.set_title("Co-DETR − RT-DETR (tỉ lệ theo hàng). Đường chéo xanh = đúng nhiều hơn; ngoài chéo / BỎ SÓT đỏ = bớt sai", fontsize=12, pad=40)
    fig.colorbar(im, ax=ax, fraction=0.04); fig.tight_layout(); fig.savefig(d / "diff_codetr_minus_rtdetr.png", dpi=140); plt.close(fig)
    # bảng
    pd.set_option("display.width", 250)
    S = pd.DataFrame(summ); S.to_csv(d / "summary.csv", index=False, float_format="%.4f")
    Mp = pd.DataFrame(maps); Mp.to_csv(d / "map.csv", index=False, float_format="%.4f")
    PC = pd.DataFrame(rows); PC.to_csv(d / "per_class.csv", index=False, float_format="%.4f")
    AP = pd.DataFrame(aps).reindex(CLASSES); AP.loc["mAP"] = AP.mean(); AP["Co-DETR v6 − RT-DETR v6"] = AP.iloc[:, 2] - AP.iloc[:, 0]; AP.to_csv(d / "ap_per_class.csv", float_format="%.4f")
    print("\n== TỔNG QUAN (val)\n" + S.round(4).to_string(index=False), flush=True)
    print("\n== mAP50-95 (val thổi phồng cho Co-DETR; FINAL = Kaggle, so sánh sạch)\n" + Mp.round(4).to_string(index=False), flush=True)
    W = PC.pivot(index="cls", columns="model").reindex(CLASSES)
    for col in ("det_recall", "cls_recall", "cls_precision", "cls_f1", "e2e_recall"):
        t = W[col].copy(); t["Δ"] = t[RUNS[1][0]] - t[RUNS[0][0]]
        print(f"\n== {col} từng lớp (val)\n" + t.round(3).to_string(), flush=True)
    print("\n== AP50-95 từng lớp (val)\n" + AP.round(4).to_string(), flush=True)
    for lab, *_ in RUNS:
        print(f"\nConfusion {lab} (hàng = thật, cột = dự đoán, cuối = bỏ sót):\n" + pd.DataFrame(Cs[lab], index=CLASSES, columns=CLASSES + ["BO_SOT"]).to_string(), flush=True)
    print(f"\n-> {d}\n=== DONE", flush=True)


if __name__ == "__main__":
    main()
