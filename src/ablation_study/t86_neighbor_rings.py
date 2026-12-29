"""GIẢ THUYẾT GNN: tế bào ác tính có láng giềng gần là tế bào ác tính, xa hơn là lành tính? Đo trên nhãn GT (train + val), LOCAL, không model.
Với mỗi lớp a và vành khoảng cách r: tỉ lệ láng giềng thuộc nhóm b. So với mốc XÁO NHÃN TRONG TỪNG ẢNH (giữ nguyên vị trí và thành phần lớp của ảnh):
  enrichment = thật / xáo. > 1 nghĩa là b xuất hiện gần a nhiều hơn mức do "cùng ảnh" đã giải thích.
Báo thêm theo slide bootstrap (khoảng tin cậy 90 %), và tỉ lệ mà ảnh chỉ chứa 1 nhóm lớn.
Chạy:  python src/ablation_study/t86_neighbor_rings.py  ->  outputs/pipeline_3/t86_rings/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import OUT, ANN_DIR, CLASSES, to_geom, slide_of   # noqa: E402

D = OUT / "t86_rings"; D.mkdir(parents=True, exist_ok=True)
RINGS = [(0, 75), (75, 150), (150, 300), (300, 600), (600, 1200)]; NB = len(RINGS); NC = len(CLASSES)
HI = [CLASSES.index(c) for c in ("HSIL", "ASCH", "SCC")]; LO = [CLASSES.index(c) for c in ("NILM", "INFL", "ASCUS", "LSIL")]; ENDO = CLASSES.index("ENDO")


def counts(xy, y, tree):
    C = np.zeros((NC, NB, NC))
    for i, p in enumerate(xy):
        ds = np.linalg.norm(xy - p, axis=1); ds[i] = np.inf
        for r, (lo, hi) in enumerate(RINGS):
            n = np.bincount(y[(ds > lo) & (ds <= hi)], minlength=NC); C[y[i], r] += n
    return C


def main():
    As = []
    for sp in ("train", "val"):
        a = pd.read_csv(ANN_DIR / f"{sp}.csv"); a["split"] = sp; As.append(a)
    a = pd.concat(As); xy = to_geom(a[["x", "y"]].to_numpy()); a["gx"], a["gy"] = xy[:, 0], xy[:, 1]; a["y"] = a.class_name.map(CLASSES.index).astype(int); a["slide"] = a.image_filename.map(slide_of)
    rng = np.random.default_rng(0); per = {}; S = 20
    for im, g in a.groupby("image_filename"):
        if len(g) < 2:
            continue
        p, y = g[["gx", "gy"]].to_numpy(), g.y.to_numpy(); real = counts(p, y, None); null = np.zeros_like(real)
        for _ in range(S):
            null += counts(p, rng.permutation(y), None)
        per.setdefault(g.slide.iloc[0], []).append((real, null / S))
    slides = sorted(per); R = {s: sum(x[0] for x in per[s]) for s in slides}; N = {s: sum(x[1] for x in per[s]) for s in slides}
    def enr(ss, group):
        r = sum(R[s] for s in ss); n = sum(N[s] for s in ss); rr = r[:, :, group].sum(2) / np.maximum(r.sum(2), 1); nn = n[:, :, group].sum(2) / np.maximum(n.sum(2), 1); return rr, nn, rr / np.maximum(nn, 1e-9)
    pd.set_option("display.width", 220); rows = []; ring_names = [f"{lo}-{hi}" for lo, hi in RINGS]
    for name, grp in (("nhóm cao (HSIL+ASCH+SCC)", HI), ("nhóm thấp (NILM+INFL+ASCUS+LSIL)", LO), ("cùng lớp", None)):
        if grp is None:
            r = sum(R[s] for s in slides); n = sum(N[s] for s in slides); tr = np.array([r[c, :, c] / np.maximum(r[c].sum(1), 1) for c in range(NC)]); tn = np.array([n[c, :, c] / np.maximum(n[c].sum(1), 1) for c in range(NC)]); e = tr / np.maximum(tn, 1e-9); boots = [(lambda rr, nn: np.array([rr[c, :, c] / np.maximum(rr[c].sum(1), 1) for c in range(NC)]) / np.maximum(np.array([nn[c, :, c] / np.maximum(nn[c].sum(1), 1) for c in range(NC)]), 1e-9))(sum(R[s] for s in b), sum(N[s] for s in b)) for b in (rng.choice(slides, len(slides)) for _ in range(300))]
        else:
            tr, tn, e = enr(slides, grp); boots = [enr(list(rng.choice(slides, len(slides))), grp)[2] for _ in range(300)]
        lo, hi = np.percentile(boots, 5, axis=0), np.percentile(boots, 95, axis=0)
        print(f"\n=== Láng giềng thuộc {name}: enrichment (thật / xáo trong ảnh) [khoảng 90 % theo slide]")
        print(pd.DataFrame({ring_names[j]: [f"{e[c, j]:.2f} [{lo[c, j]:.2f},{hi[c, j]:.2f}]" for c in range(NC)] for j in range(NB)}, index=CLASSES).to_string())
        print("   tỉ lệ thật:"); print(pd.DataFrame(tr, index=CLASSES, columns=ring_names).round(3).to_string())
        for c in range(NC):
            for j in range(NB):
                rows.append(dict(group=name, cls=CLASSES[c], ring=ring_names[j], real=tr[c, j], null=tn[c, j], enrich=e[c, j], lo=lo[c, j], hi=hi[c, j]))
    T = pd.DataFrame(rows); T.to_csv(D / "rings.csv", index=False, float_format="%.4f")
    # số láng giềng trung bình theo vành + số lớp trong ảnh
    im = a.groupby("image_filename").y.agg(lambda v: len(set(v))); print(f"\nSố lớp mỗi ảnh: trung vị {im.median():.0f}; ảnh 1 lớp {(im == 1).mean():.1%}; số tế bào/ảnh trung vị {a.groupby('image_filename').size().median():.0f}")
    print("Slide (chỉ để phân tích): tỉ lệ tế bào mỗi lớp nằm ở 3 slide nhiều nhất"); print((a.groupby(["class_name", "slide"]).size().groupby("class_name").apply(lambda s: s.sort_values(ascending=False).head(3).sum() / s.sum())).round(2).to_string())
    fig, ax = plt.subplots(1, 3, figsize=(16, 5)); colors = dict(SCC="#c0392b", HSIL="#e67e22", ASCH="#8e44ad", LSIL="#27ae60", ASCUS="#16a085", INFL="#2a78d6", NILM="#7f8c8d", ENDO="#34495e")
    for A, g in zip(ax, ("nhóm cao (HSIL+ASCH+SCC)", "nhóm thấp (NILM+INFL+ASCUS+LSIL)", "cùng lớp")):
        for c in CLASSES:
            s = T[(T.group == g) & (T.cls == c)]; A.plot(range(NB), s.enrich, marker="o", color=colors[c], label=c, lw=2 if c in ("SCC", "HSIL", "ASCH") else 1.2)
        A.axhline(1, color="#555", ls="--", lw=1); A.set_xticks(range(NB)); A.set_xticklabels(ring_names); A.set_xlabel("khoảng cách (px)"); A.set_title(f"Láng giềng: {g}", loc="left", fontsize=11, fontweight="bold"); A.grid(color="#eee"); A.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("enrichment so với xáo nhãn trong ảnh"); ax[2].legend(ncol=2, frameon=False, fontsize=9); fig.tight_layout(); fig.savefig(D / "rings.png", dpi=130); print("->", D, flush=True)


if __name__ == "__main__":
    main()
