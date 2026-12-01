"""PHÂN TÍCH · TAM GIÁC XÁC SUẤT (ternary) của vector p(lớp | tế bào): v5 (UNI2-h + LoRA) vs v6 (head cây) trên nút Co-DETR. CPU < 1 phút.
Mỗi tam giác = 3 lớp hay nhầm; mỗi điểm = 1 tế bào có nhãn thật thuộc 3 lớp đó, toạ độ = p của 3 lớp chuẩn hoá lại (tổng = 1).
Điểm càng sát đỉnh lớp thật = mô hình càng chắc và đúng; điểm dồn giữa = mơ hồ; điểm dồn đỉnh khác = nhầm tự tin.
Đo kèm (theo lớp thật): % rơi vào vùng đỉnh đúng (argmax trong 3), trung vị p(thật) chuẩn hoá, độ phân tán (entropy 3 lớp), khối lượng ngoài tam giác (1 − tổng 3 p).
Vào: stage4/pred_MS_bgC.csv (v5) + stage4/pred_MS_bgC_t90_flat_allR_cw0.csv (v6) [val, Co-DETR]; tuỳ chọn stage4/oof_t90_flat_allR_an.csv (OOF train).
Ra:  outputs/prob_triangle/triangle_val.png, triangle_train.png (nếu có OOF), triangle_stats.csv
Chạy:  bash -c "source src/riva_env.sh && python -u src/experiments/an_prob_triangle.py"
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, CLASSES   # noqa: E402

K = len(CLASSES)
TRIADS = [("ASCUS", "LSIL", "INFL"), ("ASCH", "HSIL", "INFL"), ("NILM", "INFL", "ASCUS"), ("HSIL", "SCC", "ASCH")]
COL = ["#2a6fdb", "#e0782f", "#1f9e6e"]            # màu theo lớp THẬT (đỉnh 0,1,2)
OUTD = WORK.parent / "outputs" / "prob_triangle" if (WORK.parent / "outputs").exists() else Path("outputs/prob_triangle")
VERT = np.array([[0.5, np.sqrt(3) / 2], [0.0, 0.0], [1.0, 0.0]])   # đỉnh trên, trái dưới, phải dưới


def load_val(name):
    f = WORK / "stage4" / f"pred_{name}.csv"
    d = pd.read_csv(f); d = d[(d.split == "val") & (d.y_label >= 0) & (d.y_label < K)]
    P = np.exp(d[[f"logit_{c}" for c in range(K)]].to_numpy()); P /= P.sum(1, keepdims=True)
    return P, d.y_label.to_numpy(int)


def load_oof():
    f = WORK / "stage4" / "oof_t90_flat_allR_an.csv"
    if not f.exists():
        return None
    O = pd.read_csv(f); y = O.Y.to_numpy(int); m = y < K; out = {}
    for t in ("v5", "v6"):
        J = O[[f"{t}_{c}" for c in range(K)]].to_numpy()[m]; out[t] = (J / np.clip(J.sum(1, keepdims=True), 1e-12, None), y[m])
    return out


def tri_xy(Q):
    return Q @ VERT


def draw_frame(ax, names):
    ax.plot(*np.r_[VERT, VERT[:1]].T, color="#888", lw=1)
    c = VERT.mean(0)
    for i in range(3):                                     # đường chia vùng argmax (từ tâm tới trung điểm cạnh)
        mid = (VERT[(i + 1) % 3] + VERT[(i + 2) % 3]) / 2; ax.plot([c[0], mid[0]], [c[1], mid[1]], color="#bbb", lw=0.8, ls="--")
    off = [(0, 0.045), (-0.06, -0.05), (0.06, -0.05)]
    for i, n in enumerate(names):
        ax.text(VERT[i, 0] + off[i][0], VERT[i, 1] + off[i][1], n, ha="center", va="center", fontsize=11, fontweight="bold", color=COL[i])
    ax.set_xlim(-0.12, 1.12); ax.set_ylim(-0.1, 0.95); ax.set_aspect("equal"); ax.axis("off")


def stats(P, y, names, tag, src):
    idx = [CLASSES.index(n) for n in names]; rows = []
    for i, n in enumerate(names):
        m = y == idx[i]
        if m.sum() == 0:
            continue
        S = P[m][:, idx]; tot = S.sum(1); Q = S / np.clip(tot[:, None], 1e-12, None); H = -(Q * np.log(np.clip(Q, 1e-12, 1))).sum(1) / np.log(3)
        rows.append(dict(nguon=src, model=tag, tam_giac="/".join(names), lop_that=n, n=int(m.sum()), dung_vung_pct=100 * np.mean(Q.argmax(1) == i),
                         p_that_tv=np.median(Q[:, i]), entropy3_tv=np.median(H), ngoai_tam_giac_tv=np.median(1 - tot),
                         p_that_8lop_tv=np.median(P[m, idx[i]]), dung_argmax8_pct=100 * np.mean(P[m].argmax(1) == idx[i])))
    return rows


def figure(data, src, fn):
    fig, axes = plt.subplots(2, len(TRIADS), figsize=(4.2 * len(TRIADS), 9.6)); rows = []
    for r, tag in enumerate(("v5", "v6")):
        P, y = data[tag]
        for k, names in enumerate(TRIADS):
            ax = axes[r, k]; idx = [CLASSES.index(n) for n in names]; draw_frame(ax, names)
            for i in range(3):
                m = y == idx[i]
                if m.sum() == 0:
                    continue
                S = P[m][:, idx]; tot = S.sum(1); Q = S / np.clip(tot[:, None], 1e-12, None); xy = tri_xy(Q)
                ax.scatter(xy[:, 0], xy[:, 1], s=10 + 30 * tot, c=COL[i], alpha=0.45, edgecolors="white", linewidths=0.4, label=f"thật {names[i]} (n={m.sum()})")
                ax.scatter(*np.median(xy, 0), s=140, marker="X", c=COL[i], edgecolors="black", linewidths=1, zorder=5)
            rs = stats(P, y, names, tag, src); rows += rs
            txt = "\n".join(f"{q['lop_that']}: đúng vùng {q['dung_vung_pct']:.0f}% · p̃ {q['p_that_tv']:.2f}" for q in rs)
            ax.text(0.5, -0.09, txt, transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color="#333")
            ax.legend(loc="upper left", fontsize=7.5, frameon=False, bbox_to_anchor=(-0.05, 1.02))
            if k == 0:
                ax.text(-0.18, 0.5, {"v5": "v5\nUNI2-h + LoRA", "v6": "v6\nhead cây HGB"}[tag], transform=ax.transAxes, ha="center", va="center", fontsize=12, fontweight="bold", rotation=90)
    fig.suptitle(f"Tam giác xác suất p(lớp | tế bào), chuẩn hoá trong 3 lớp · {src}\n(chấm = 1 tế bào, màu = lớp THẬT, cỡ = tổng p của 3 lớp; X = trung vị; nét đứt = biên argmax)", fontsize=12)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94), h_pad=7); OUTD.mkdir(parents=True, exist_ok=True); fig.savefig(OUTD / fn, dpi=130); plt.close(fig)
    print(f"   -> {OUTD / fn}", flush=True); return rows


def main():
    rows = []
    print("[tri] val Co-DETR ...", flush=True)
    val = {"v5": load_val("MS_bgC"), "v6": load_val("MS_bgC_t90_flat_allR_cw0")}
    print(f"   val: {len(val['v5'][1])} tế bào có nhãn (v5) / {len(val['v6'][1])} (v6)", flush=True)
    rows += figure(val, "VAL 131 ảnh (nút Co-DETR)", "triangle_val.png")
    oof = load_oof()
    if oof is not None:
        print(f"[tri] OOF train: {len(oof['v5'][1])} tế bào ...", flush=True); rows += figure(oof, "OOF train (5 fold)", "triangle_train.png")
    else:
        print("[tri] thiếu oof_t90_flat_allR_an.csv -> bỏ hình train", flush=True)
    T = pd.DataFrame(rows); T.to_csv(OUTD / "triangle_stats.csv", index=False, float_format="%.4f"); pd.set_option("display.width", 250)
    W = T.pivot_table(index=["nguon", "tam_giac", "lop_that"], columns="model", values=["dung_vung_pct", "p_that_tv", "entropy3_tv", "ngoai_tam_giac_tv"], sort=False)
    print("\n== Số đo tam giác (v5 vs v6; dung_vung = argmax trong 3 lớp đúng; p_that_tv = trung vị p(thật) chuẩn hoá 3 lớp; entropy3 0 = chắc, 1 = giữa tâm)\n" + W.round(3).to_string(), flush=True)
    print("=== DONE", flush=True)


if __name__ == "__main__":
    main()
