"""MINH HOẠ + CHỨNG MINH 2 phát hiện (chạy LOCAL, nhẹ RAM: đọc từng ảnh):
 (1) 4 slide LSIL_28, HSIL_14, HSIL_15, HSIL_18 gây ~75 % lỗi phân loại val  (từ t72: slides.csv, v5_bg τ = 1)
 (2) Lối tắt màu NILM / INFL: độ xanh bào tương b = (B − R) / (B + R), trung bình pixel không phải nền trắng trong ô 80 px quanh tâm tế bào.
     - Trên GT: b tách NILM / INFL ở train (AUC) nhưng không ở val  -> tương quan giả theo slide
     - Dự đoán v5 trên val: NILM bị gọi INFL xanh hơn NILM còn lại; % NILM -> INFL theo slide bám độ xanh của slide
Lỗi của v5 lấy từ t72 cells_errors.csv (detection đã ghép GT bị đoán sai); tế bào GT không có trong file = đoán đúng hoặc không được phát hiện (~4 %).
Chạy:  python src/ablation_study/t79_slide_color_proof.py
Kết quả: outputs/pipeline_3/t79_proof/{fig1_slide_errors.png, fig2_color_shortcut.png, fig3_patches.png, cells_blue.csv}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import OUT, ANN_DIR, to_geom, slide_of, load_image            # noqa: E402

T72 = OUT / "t72_slide_confusion" / "v5_bg"
D = OUT / "t79_proof"; D.mkdir(parents=True, exist_ok=True)
C_INFL, C_NILM, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
TOP4 = ["LSIL_28", "HSIL_14", "HSIL_15", "HSIL_18"]
HALF = 40
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def blueness(img, x, y):
    h, w = img.shape[:2]
    x0, x1, y0, y1 = max(0, int(x) - HALF), min(w, int(x) + HALF), max(0, int(y) - HALF), min(h, int(y) + HALF)
    p = img[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
    p = p[p.mean(1) < 215]                                                 # bỏ nền trắng
    if len(p) < 50:
        return np.nan
    return float(((p[:, 2] - p[:, 0]) / (p[:, 2] + p[:, 0] + 1e-6)).mean())


def cell_table():
    f = D / "cells_blue.csv"
    if f.exists():
        return pd.read_csv(f)
    rows = []
    for sp in ("train", "val"):
        ann = pd.read_csv(ANN_DIR / f"{sp}.csv")
        ann = ann[ann.class_name.isin(["NILM", "INFL"])].copy()
        g = to_geom(ann[["x", "y"]].to_numpy()); ann["gx"], ann["gy"] = g[:, 0], g[:, 1]
        for k, (im, a) in enumerate(ann.groupby("image_filename")):
            img = load_image(im)
            for r in a.itertuples():
                rows.append(dict(split=sp, image_filename=im, slide=slide_of(im), cls=r.class_name, x=r.x, y=r.y, gx=r.gx, gy=r.gy,
                                 blue=blueness(img, r.gx, r.gy)))
            if k % 100 == 0:
                print(f"  {sp}: {k} ảnh", flush=True)
    t = pd.DataFrame(rows); t.to_csv(f, index=False)
    return t


def fig1():
    s = pd.read_csv(T72 / "slides.csv").sort_values("n_cells", ascending=False).reset_index(drop=True)
    s["pct_err"] = s.n_err / s.n_err.sum(); s["pct_cell"] = s.n_cells / s.n_cells.sum()
    top = s.slide.isin(TOP4); acc_all = 1 - s.n_err.sum() / s.n_cells.sum()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw=dict(width_ratios=[1, 1.25]))
    x = np.arange(len(s)); w = 0.38
    a1.bar(x - w / 2, s.pct_cell * 100, w, color="#b7b6b1", label="% số tế bào của val")
    a1.bar(x + w / 2, s.pct_err * 100, w, color=C_INFL, label="% số lỗi của val")
    for i, r in s.iterrows():
        a1.text(i, max(r.pct_cell, r.pct_err) * 100 + 0.8, f"acc\n{r.acc:.2f}", ha="center", fontsize=8.5, color=INK)
    a1.set_xticks(x); a1.set_xticklabels(s.slide, rotation=40, ha="right"); a1.legend(frameon=False, loc="upper right")
    a1.set_ylabel("%"); a1.set_ylim(0, 36); a1.grid(axis="y", color=GRID); a1.set_axisbelow(True)
    c4, e4 = s[top].pct_cell.sum(), s[top].pct_err.sum()
    a1.set_title(f"A. 4 slide lớn nhất chứa {c4:.0%} tế bào và {e4:.0%} lỗi\n-> lỗi tỉ lệ với kích thước; acc chung {acc_all:.3f}, acc từng slide 0.23 – 1.00",
                 loc="left", fontsize=11.5, fontweight="bold")
    # B: cùng một kiểu nhầm, tỉ lệ theo slide (chỉ slide có >= 10 tế bào lớp thật)
    P = pd.read_csv(T72 / "pairs_by_slide.csv")
    mix = {r.slide: {k: int(v) for k, v in (t.split(":") for t in r.true_mix.split())} for r in s.itertuples()}
    pairs = ["NILM->INFL", "INFL->NILM", "INFL->LSIL", "LSIL->HSIL", "HSIL->SCC", "ENDO->SCC", "ASCH->HSIL"]
    sl = list(s.slide); M = np.full((len(pairs), len(sl)), np.nan)
    for i, pr in enumerate(pairs):
        tc = pr.split("->")[0]
        for j, z in enumerate(sl):
            n = mix[z].get(tc, 0)
            if n >= 10:
                q = P[(P.slide == z) & (P.pair == pr)]
                M[i, j] = q.n.sum() / n * 100
    im = a2.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(len(pairs)):
        for j in range(len(sl)):
            if np.isnan(M[i, j]):
                a2.text(j, i, "·", ha="center", va="center", color=MUTED)
            else:
                a2.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=9, color="white" if M[i, j] > 55 else INK)
    a2.set_xticks(range(len(sl))); a2.set_xticklabels(sl, rotation=40, ha="right"); a2.set_yticks(range(len(pairs))); a2.set_yticklabels(pairs)
    a2.spines[:].set_visible(False); fig.colorbar(im, ax=a2, fraction=0.03, label="% tế bào lớp thật bị gọi sai theo kiểu này")
    a2.set_title("B. CÙNG một kiểu nhầm, tỉ lệ rất khác giữa các slide (· = slide có < 10 tế bào lớp đó)\n"
                 "vd. HSIL->SCC 0 – 86 %, NILM->INFL 0 – 84 %, INFL->NILM 0 – 73 %", loc="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(); fig.savefig(D / "fig1_slide_errors.png", dpi=150); plt.close(fig)
    print(pd.DataFrame(M.round(0), index=pairs, columns=sl).to_string())
    return s


def fig2(t):
    e = pd.read_csv(T72 / "cells_errors.csv")
    v = t[t.split == "val"].copy()
    # toạ độ trong cells_errors là toạ độ DETECTION (đã ghép GT <= 15 px) -> gán cho GT cùng lớp gần nhất trong ảnh
    from scipy.spatial import cKDTree
    v["pred"] = "đúng / sót"; v = v.reset_index(drop=True)
    for (im, c), g in e[e.true_cls.isin(["NILM", "INFL"])].groupby(["image_filename", "true_cls"]):
        cand = v[(v.image_filename == im) & (v.cls == c)]
        if not len(cand):
            continue
        d, j = cKDTree(cand[["x", "y"]].to_numpy()).query(g[["x_label", "y_label_coord"]].to_numpy())
        ok = d <= 20
        v.loc[cand.index[j[ok]], "pred"] = g.pred_cls.to_numpy()[ok]
    nil = v[v.cls == "NILM"]; nil_inf = nil[nil.pred == "INFL"]; nil_ok = nil[nil.pred == "đúng / sót"]
    inf = v[v.cls == "INFL"]; inf_nil = inf[inf.pred == "NILM"]; inf_ok = inf[inf.pred == "đúng / sót"]
    print(f"khớp lỗi NILM->INFL {len(nil_inf)}, INFL->NILM {len(inf_nil)} (t72 có {((e.true_cls=='NILM')&(e.pred_cls=='INFL')).sum()}, "
          f"{((e.true_cls=='INFL')&(e.pred_cls=='NILM')).sum()})")
    auc = {}
    for sp in ("train", "val"):
        d = t[(t.split == sp) & t.blue.notna()]; auc[sp] = roc_auc_score(d.cls == "INFL", d.blue)
    fig, ax = plt.subplots(2, 2, figsize=(14, 10.5))
    bins = np.linspace(-0.45, 0.65, 45)
    for a, sp in zip(ax[0], ("train", "val")):
        d = t[(t.split == sp) & t.blue.notna()]
        for c, col in (("NILM", C_NILM), ("INFL", C_INFL)):
            x = d[d.cls == c].blue
            a.hist(x, bins, density=True, histtype="stepfilled", alpha=0.35, color=col)
            a.hist(x, bins, density=True, histtype="step", lw=2, color=col, label=f"{c} GT (n={len(x)}, trung vị {x.median():+.2f})")
        a.set_title(f"{'A' if sp == 'train' else 'B'}. GT {sp.upper()}: độ xanh tách NILM / INFL?  AUC = {auc[sp]:.3f}", loc="left", fontweight="bold")
        a.set_xlabel("độ xanh bào tương  (B − R) / (B + R)   ← hồng | xanh →"); a.set_ylabel("mật độ"); a.legend(frameon=False, fontsize=9.5)
        a.grid(axis="y", color=GRID); a.set_axisbelow(True)
    a = ax[1, 0]
    groups = [("NILM\nv5 đúng", nil_ok.blue, C_NILM), ("NILM\nv5 gọi INFL", nil_inf.blue, C_INFL),
              ("INFL\nv5 đúng", inf_ok.blue, C_INFL), ("INFL\nv5 gọi NILM", inf_nil.blue, C_NILM)]
    bp = a.boxplot([g[1].dropna() for g in groups], widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=2))
    for p, g in zip(bp["boxes"], groups):
        p.set_facecolor(g[2]); p.set_alpha(0.45); p.set_edgecolor(g[2])
    for i, g in enumerate(groups, 1):
        a.text(i, g[1].quantile(0.9) + 0.03, f"trung vị {g[1].median():+.2f}\nn={g[1].notna().sum()}", ha="center", fontsize=9)
    a.set_xticks(range(1, 5)); a.set_xticklabels([g[0] for g in groups]); a.axhline(0, color=GRID, lw=1)
    a.set_ylabel("độ xanh bào tương"); a.set_title("C. VAL: lỗi đi theo màu\n(màu hộp = lớp v5 dự đoán)", loc="left", fontweight="bold")
    a = ax[1, 1]
    rows = []
    for s_, g in nil.groupby("slide"):
        if len(g) >= 15:
            rows.append(dict(slide=s_, n=len(g), blue=g.blue.median(), pct=(g.pred == "INFL").mean() * 100))
    S = pd.DataFrame(rows); rho = spearmanr(S.blue, S.pct)[0]
    a.scatter(S.blue, S.pct, s=S.n * 0.6 + 20, color=C_INFL, alpha=0.75, edgecolor="white", lw=2, zorder=3)
    for r in S.itertuples():
        a.annotate(f"{r.slide} ({r.n} NILM)", (r.blue, r.pct), xytext=(7, -3), textcoords="offset points", fontsize=9)
    a.set_xlabel("độ xanh trung vị của NILM trong slide"); a.set_ylabel("% NILM bị v5 gọi là INFL"); a.grid(color=GRID); a.set_axisbelow(True)
    a.set_title(f"D. VAL theo slide: slide càng xanh,\nNILM càng bị gọi INFL (Spearman ρ = {rho:.2f}, {len(S)} slide)", loc="left", fontweight="bold")
    tr = t[t.split == "train"].groupby("slide").agg(blue=("blue", "median"), infl=("cls", lambda c: (c == "INFL").mean()), n=("cls", "size"))
    tr = tr[tr.n >= 15]; rho_tr = spearmanr(tr.blue, tr.infl)[0]
    fig.suptitle(f"Lối tắt màu NILM / INFL · trên TRAIN, slide xanh có nhiều INFL hơn (Spearman ρ = {rho_tr:.2f}, {len(tr)} slide) -> model học 'xanh = INFL'",
                 fontsize=12.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(D / "fig2_color_shortcut.png", dpi=150); plt.close(fig)
    S.sort_values("pct", ascending=False).to_csv(D / "val_slide_nilm_infl.csv", index=False, float_format="%.3f")
    print(f"AUC độ xanh NILM/INFL: train {auc['train']:.3f}  val {auc['val']:.3f} | Spearman slide train (độ xanh vs % INFL) {rho_tr:.2f} | val (độ xanh vs % NILM->INFL) {rho:.2f}")
    print(S.sort_values("pct", ascending=False).round(3).to_string(index=False))
    return nil_inf, nil_ok


def fig3(nil_inf, nil_ok, k=8):
    rng = np.random.default_rng(0)
    pick = lambda d: d.dropna(subset=["blue"]).iloc[rng.permutation(len(d.dropna(subset=["blue"])))[:k]]
    rows = [("NILM thật, v5 gọi INFL", pick(nil_inf)), ("NILM thật, v5 gọi đúng NILM", pick(nil_ok))]
    fig, ax = plt.subplots(2, k, figsize=(2.1 * k, 5.2))
    for i, (name, d) in enumerate(rows):
        for j in range(k):
            a = ax[i, j]; a.axis("off")
            if j >= len(d):
                continue
            r = d.iloc[j]; img = load_image(r.image_filename); H, W = img.shape[:2]
            x, y = int(r.gx), int(r.gy); c = img[max(0, y - 56):min(H, y + 56), max(0, x - 56):min(W, x + 56)]
            a.imshow(c); a.set_title(f"{r.slide}\nxanh {r.blue:+.2f}", fontsize=8.5)
        ax[i, 0].text(-0.08, 0.5, name, transform=ax[i, 0].transAxes, rotation=90, va="center", ha="right", fontsize=10, fontweight="bold")
    fig.suptitle("Tế bào NILM (GT) trên val, chọn ngẫu nhiên: hàng trên bị gọi INFL -> bào tương xanh; hàng dưới gọi đúng -> phần lớn hồng / nhạt hơn",
                 fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0.02, 0, 1, 0.95)); fig.savefig(D / "fig3_patches.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    s = fig1()
    t = cell_table()
    ni, no = fig2(t); fig3(ni, no)
    print("->", D)
