"""NHẦM LẪN THEO SLIDE trên val: bảng thống kê + ảnh minh hoạ các patch nhầm giữa các cặp nhãn TRONG từng slide.
Tế bào = detection đã ghép GT (y_label >= 0) của stage4/pred_<--preds>.csv; dự đoán = argmax 8 lớp (đã chỉnh τ nếu --la_tau > 0, như bản nộp).

Kết quả (<RIVA3_OUT>/t72_slide_confusion/<--name>/):
  slides.csv          mỗi slide: số tế bào, số ảnh, accuracy, số lỗi, % lỗi của toàn val, nhãn thật / dự đoán phổ biến
  pairs_by_slide.csv  mỗi (slide, thật a, đoán b): số tế bào, % của hàng a trong slide, % của cặp trên toàn val
  cells_errors.csv    DANH SÁCH từng tế bào nhầm: ảnh, toạ độ (nhãn), thật, đoán, p(thật), p(đoán), p_tế_bào, hạng lớp thật
  <slide>.png         1 ảnh / slide: ma trận nhầm của slide (trái) + lưới patch (phải): mỗi hàng = 1 cặp nhầm lớn nhất của slide,
                      các ô đầu = tế bào a bị đoán b (viền đỏ, tự tin nhất trước), 2 ô cuối = 1 tế bào a đúng + 1 tế bào b đúng
                      CÙNG slide để so (viền xanh). Chú thích ô: ảnh, p(a) / p(b).
  overview.png        ma trận nhầm của mọi slide xếp cạnh nhau (chuẩn hoá theo hàng)
Chạy:  python src/ablation_study/t72_slide_confusion.py --preds MS_bg --name v5_bg --la_tau 1
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                          # noqa: E402
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402
from matplotlib.colors import LinearSegmentedColormap                    # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, ANN_DIR, CLASSES, load_image, slide_of, to_label   # noqa: E402
from geom import extract_patches                                                 # noqa: E402

N = len(CLASSES)
CMAP = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def load(a):
    d = pd.read_csv(WORK / "stage4" / f"pred_{a.preds}.csv")
    d = d[(d.split == "val") & (~d.source_gt.astype(bool)) & (d.y_label >= 0)].reset_index(drop=True)
    L = d[[f"logit_{c}" for c in range(N)]].to_numpy()
    if a.la_tau:
        ann = pd.read_csv(ANN_DIR / "train.csv")
        pr = np.bincount(ann["class"].astype(int), minlength=N) / len(ann)
        L = L + a.la_tau * np.log(pr)[None]
    P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    d["true"], d["pred"] = d.y_label.astype(int), P.argmax(1)
    d["p_true"], d["p_pred"] = P[np.arange(len(d)), d["true"]], P[np.arange(len(d)), d["pred"]]
    d["rank_true"] = (-P).argsort(1).argsort(1)[np.arange(len(d)), d["true"]] + 1
    d["slide"] = d.image_filename.map(slide_of)
    return d, P


def cm_of(g):
    cm = np.zeros((N, N), int); np.add.at(cm, (g["true"].to_numpy(), g["pred"].to_numpy()), 1)
    return cm


def draw_cm(ax, cm, title):
    R = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    ax.imshow(R, cmap=CMAP, vmin=0, vmax=1)
    for i in range(N):
        for j in range(N):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=6.5, color="white" if R[i, j] > 0.45 else "#1f1f1f",
                        fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(N), [c[:4] for c in CLASSES], fontsize=6.5, rotation=90); ax.set_yticks(range(N), [c[:4] for c in CLASSES], fontsize=6.5)
    ax.set_xlabel("dự đoán", fontsize=7); ax.set_ylabel("thật", fontsize=7); ax.set_title(title, fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def patches(rows, size):
    out = []
    for f, g in rows.groupby("image_filename", sort=False):
        img = load_image(f)
        p, _ = extract_patches(img, g[["x", "y"]].to_numpy(), size, fill=255.0)
        for k, i in enumerate(g.index):
            out.append((i, p[k].permute(1, 2, 0).numpy().clip(0, 255).astype(np.uint8)))
    m = dict(out)
    return [m[i] for i in rows.index]


def slide_figure(g, slide, a, dst):
    cm = cm_of(g)
    err = g[g["true"] != g["pred"]]
    top = err.groupby(["true", "pred"]).size().sort_values(ascending=False)
    top = top[top >= a.min_pair].head(a.max_pairs)
    nrow = max(1, len(top)); ncol = a.n_err + 2
    fig = plt.figure(figsize=(2.6 + 1.25 * ncol, max(3.0, 1.45 * nrow + 0.6)), dpi=130)
    gs = fig.add_gridspec(nrow, ncol + 2, width_ratios=[2.2, 0.15] + [1] * ncol, wspace=0.08, hspace=0.35)
    draw_cm(fig.add_subplot(gs[:, 0]), cm, f"{slide}\n{len(g)} tế bào · acc {np.mean(g['true'] == g['pred']):.2f}")
    for r, ((ti, pi), n) in enumerate(top.items()):
        e = err[(err["true"] == ti) & (err["pred"] == pi)].sort_values("p_pred", ascending=False).head(a.n_err)
        ok_a = g[(g["true"] == ti) & (g["pred"] == ti)].sort_values("p_true", ascending=False).head(1)
        ok_b = g[(g["true"] == pi) & (g["pred"] == pi)].sort_values("p_true", ascending=False).head(1)
        cells = [(row, "err") for _, row in e.iterrows()] + [(row, "ok_a") for _, row in ok_a.iterrows()] + [(row, "ok_b") for _, row in ok_b.iterrows()]
        sel = pd.DataFrame([c[0] for c in cells]) if cells else pd.DataFrame()
        ims = patches(sel, a.patch) if len(sel) else []
        cols = list(range(len(e))) + [ncol - 2] * len(ok_a) + [ncol - 1] * len(ok_b)
        for (row, kind), im, c in zip(cells, ims, cols):
            ax = fig.add_subplot(gs[r, c + 2]); ax.imshow(im)
            h = a.patch / 2; ax.add_patch(plt.Rectangle((h - 50, h - 50), 100, 100, fill=False, lw=0.8, ec="#ffffff", ls="--"))
            col = "#d03b3b" if kind == "err" else "#2e9e5b"
            for s in ax.spines.values():
                s.set_edgecolor(col); s.set_linewidth(2.2)
            ax.set_xticks([]); ax.set_yticks([])
            lab = {"err": f"{CLASSES[ti][:5]}→{CLASSES[pi][:5]}", "ok_a": f"{CLASSES[ti][:5]} đúng", "ok_b": f"{CLASSES[pi][:5]} đúng"}[kind]
            txt = f"{row['p_true']:.2f} / {row['p_pred']:.2f}" if kind == "err" else f"p {row['p_true']:.2f}"
            ax.set_title(f"{lab}\n{txt}", fontsize=6, pad=2)
            ax.set_xlabel(row["image_filename"].replace(".png", ""), fontsize=5, labelpad=1)
    fig.suptitle(f"{slide}: các cặp nhầm lớn nhất (đỏ = bị nhầm, tự tin nhất trước, ghi p(thật) / p(đoán); xanh = tế bào đúng cùng slide; nét đứt = box 100 px)",
                 fontsize=8, y=0.995)
    fig.savefig(dst, bbox_inches="tight", facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="MS_bg"); ap.add_argument("--name", default="v5_bg")
    ap.add_argument("--la_tau", type=float, default=1.0, help="chỉnh logit như bản nộp (0 = argmax thô của v5)")
    ap.add_argument("--slides", nargs="*", default=[], help="chỉ các slide này (mặc định: mọi slide val)")
    ap.add_argument("--n_err", type=int, default=6, help="số patch nhầm mỗi cặp"); ap.add_argument("--max_pairs", type=int, default=5)
    ap.add_argument("--min_pair", type=int, default=3); ap.add_argument("--patch", type=int, default=160)
    a = ap.parse_args()
    d, P = load(a)
    out = OUT / "t72_slide_confusion" / a.name; out.mkdir(parents=True, exist_ok=True)
    n_err_all = int((d["true"] != d["pred"]).sum())
    rows = []
    for s, g in d.groupby("slide"):
        e = g["true"] != g["pred"]
        rows.append(dict(slide=s, n_cells=len(g), n_images=g.image_filename.nunique(), acc=float(1 - e.mean()), n_err=int(e.sum()),
                         pct_of_val_errors=float(e.sum() / max(1, n_err_all)),
                         true_mix=" ".join(f"{CLASSES[k]}:{v}" for k, v in g["true"].value_counts().items()),
                         pred_mix=" ".join(f"{CLASSES[k]}:{v}" for k, v in g["pred"].value_counts().items())))
    slides = pd.DataFrame(rows).sort_values("n_err", ascending=False)
    slides.to_csv(out / "slides.csv", index=False, float_format="%.3f")
    pr = []
    tot = d[d["true"] != d["pred"]].groupby(["true", "pred"]).size()
    for (s, ti, pi), n in d[d["true"] != d["pred"]].groupby(["slide", "true", "pred"]).size().items():
        pr.append(dict(slide=s, pair=f"{CLASSES[ti]}->{CLASSES[pi]}", n=int(n), pct_row_in_slide=float(n / ((d.slide == s) & (d["true"] == ti)).sum()),
                       pct_of_pair_in_val=float(n / tot[(ti, pi)])))
    pairs = pd.DataFrame(pr).sort_values("n", ascending=False); pairs.to_csv(out / "pairs_by_slide.csv", index=False, float_format="%.3f")
    err = d[d["true"] != d["pred"]].copy()
    lab = to_label(err[["x", "y"]].to_numpy()); err["x_label"], err["y_label_coord"] = lab[:, 0], lab[:, 1]
    err["true_cls"] = err["true"].map(dict(enumerate(CLASSES))); err["pred_cls"] = err["pred"].map(dict(enumerate(CLASSES)))
    err.sort_values(["slide", "true_cls", "pred_cls", "p_pred"], ascending=[True, True, True, False])[
        ["slide", "image_filename", "x_label", "y_label_coord", "true_cls", "pred_cls", "p_true", "p_pred", "rank_true", "plab", "det_score"]
    ].to_csv(out / "cells_errors.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print(f"== {a.name} (τ = {a.la_tau}): {len(d)} tế bào val, {n_err_all} lỗi, {d.slide.nunique()} slide")
    print(slides.round(3).to_string(index=False))
    print("\n== 20 cặp (slide, nhầm) lớn nhất"); print(pairs.head(20).round(3).to_string(index=False))
    # tổng quan: ma trận mọi slide
    ss = list(slides.slide)
    k = int(np.ceil(len(ss) / 4))
    fig, axs = plt.subplots(k, 4, figsize=(13, 3.3 * k), dpi=130)
    for ax, s in zip(axs.ravel(), ss):
        g = d[d.slide == s]; draw_cm(ax, cm_of(g), f"{s} · {len(g)} tb · acc {np.mean(g['true'] == g['pred']):.2f}")
    for ax in axs.ravel()[len(ss):]:
        ax.axis("off")
    fig.suptitle(f"Ma trận nhầm theo slide (val, {a.name}, τ = {a.la_tau}; màu = tỉ lệ theo hàng, số = số tế bào)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "overview.png", facecolor="white"); plt.close(fig)
    for s in (a.slides or ss):
        g = d[d.slide == s]
        if len(g):
            slide_figure(g, s, a, out / f"{s}.png"); print(f"   -> {out / (s + '.png')}", flush=True)
    print("->", out)
