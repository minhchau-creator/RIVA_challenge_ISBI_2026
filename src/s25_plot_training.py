"""BLOCK 25 — Vẽ đồ thị huấn luyện của ver1 từ log gốc (không chạy lại mô hình).
Chạy:  python src/s25_plot_training.py
Đầu vào: logs/det_train.log, logs/chain_slidefolds.log, logs/s11_slidefolds.log
Kết quả: results/do_thi_huan_luyen.png  và  results/do_thi_huan_luyen.csv
"""
import re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path(__file__).resolve().parents[1]      # thư mục gốc repo
doc = lambda f: re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", (H / "logs" / f).read_text(errors="ignore")).replace("\r", "\n")
# 1) RT-DETR: dòng cuối mỗi epoch + dòng "all" ngay sau nó
det, ep = {}, 0
for l in doc("det_train.log").split("\n"):
    m = re.match(r"\s+(\d+)/50\s+\S+G\s+([\d.]+)\s+([\d.]+)\s+([\d.]+).*100%", l)
    if m: ep = int(m[1]); det[ep] = [float(m[i]) for i in (2, 3, 4)] + [np.nan]
    m = re.match(r"\s+all\s+131\s+2682\s+\S+\s+\S+\s+\S+\s+([\d.]+)", l)
    if m and ep and np.isnan(det[ep][3]): det[ep][3] = float(m[1])
det = pd.DataFrame(det, index=["GIoU", "phân loại", "L1", "val mAP50-95"]).T
s1 = {(int(a), int(b)): float(c) for a, b, c in re.findall(r"^fold (\d) epoch (\d+)/8 loss ([\d.]+)", doc("chain_slidefolds.log"), re.M)}
s2 = {(int(a), int(b)): float(c) for a, b, c in re.findall(r"^\[gatv2\] fold (\d) epoch (\d+)/30 loss ([\d.]+)", doc("s11_slidefolds.log"), re.M)}
s1, s2 = pd.Series(s1).unstack(0), pd.Series(s2).unstack(0)
assert len(det) == 20 and s1.shape == (8, 5) and s2.shape == (5, 5), (len(det), s1.shape, s2.shape)

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8a86", "axes.grid": True,
                     "grid.color": "#e6e6e2", "grid.linewidth": .7, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left"})
C = ["#2a78d6", "#eb6834", "#1baa7a"]; vn = lambda x, n=3: f"{x:.{n}f}".replace(".", ",")
fig, ax = plt.subplots(4, 1, figsize=(15 / 2.54, 23 / 2.54))
for c, k in zip(C, ["GIoU", "phân loại", "L1"]): ax[0].plot(det.index, det[k], color=c, lw=2, label=k)
ax[0].legend(frameon=False, ncol=3); ax[0].set_title("(a) RT-DETR-L: loss trên tập train"); ax[0].set_ylabel("loss")
b = det["val mAP50-95"].idxmax(); ax[1].plot(det.index, det["val mAP50-95"], color=C[0], lw=2); ax[1].plot(b, det["val mAP50-95"][b], "o", color=C[0], ms=8)
ax[1].annotate(f"epoch {b}: {vn(det['val mAP50-95'][b])} (được chọn)", (b, det["val mAP50-95"][b]), xytext=(0, -62), textcoords="offset points", ha="center", arrowprops=dict(arrowstyle="-", color="#8a8a86", lw=.8))
ax[1].set_title("(b) RT-DETR-L: mAP50-95 trên val, không xét lớp"); ax[1].set_ylabel("mAP50-95")
for a, s, t in ((ax[2], s1, "(c) Giai đoạn 1, cross-attention: focal loss trên tập train"), (ax[3], s2, "(d) Giai đoạn 2, GATv2: focal loss trên tập train")):
    for f in s: a.plot(s.index, s[f], color="#9a9a95", lw=1, label="từng fold" if f == 0 else None)
    m = s.mean(axis=1); a.plot(m.index, m, color=C[0], lw=2, marker="o" if len(m) < 6 else None, ms=6, label="trung bình 5 fold"); a.legend(frameon=False)
    a.annotate(vn(m.iloc[-1]), (m.index[-1], m.iloc[-1]), xytext=(0, 9), textcoords="offset points", ha="center"); a.set_title(t); a.set_ylabel("focal loss"); a.set_xticks(m.index)
for a in ax[:2]: a.set_xticks(range(2, 21, 2))
ax[0].set_yticks([0, .4, .8, 1.2])
for a in ax: a.set_xlabel("epoch"); a.set_ylim(bottom=0); a.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
plt.tight_layout(); plt.savefig(H / "results/do_thi_huan_luyen.png", dpi=200, facecolor="white")
pd.concat([det.stack().rename("gia_tri").rename_axis(["epoch", "dai_luong"]).reset_index().assign(phan="RT-DETR")] + [s.stack().rename("gia_tri").rename_axis(["epoch", "dai_luong"]).reset_index().assign(phan=p) for s, p in ((s1, "giai đoạn 1, theo fold"), (s2, "giai đoạn 2 GATv2, theo fold"))]).to_csv(H / "results/do_thi_huan_luyen.csv", index=False)
print(det.round(3).to_string()); print(s1.mean(axis=1).round(3).to_dict(), s2.mean(axis=1).round(3).to_dict())
