"""CHỈ ĐỌC: in dữ liệu thật + log của các bước data_preparation (để viết tài liệu code). Không ghi file nào.

Chạy:  source scripts/_common.sh && python -u src/experiments/show_data_preparation.py --save ms_bgT1 --oof MS_bg_oofall --base MS_bgT1
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, CLASSES                                                              # noqa: E402
from stage2.data_preparation.training_samples import build_training_samples, sampling_weights  # noqa: E402
from stage2.stage_2a_uni2h_lora.prediction_files import PRED_DIR, load_pred, node_dir, joint_logp, conf_of, norm_logp, BG  # noqa: E402
from stage2.stage_2a_uni2h_lora.node_selection import select_nodes                               # noqa: E402

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.precision", 4)
NAMES = {**{c: n for c, n in enumerate(CLASSES)}, -1: "nền", 8: "nền"}


def head(title, df, n=5):
    print(f"\n========== {title}: shape {df.shape}")
    print({c: str(t) for c, t in df.dtypes.items()})
    print(df.head(n).to_string())


ap = argparse.ArgumentParser()
ap.add_argument("--save", default="ms_bgT1"); ap.add_argument("--oof", default="MS_bg_oofall"); ap.add_argument("--base", default="MS_bgT1")
ap.add_argument("--nodes", default="nodes.csv")
a = ap.parse_args()
print("WORK =", WORK)

# 1. nodes.csv (đầu vào training_samples)
nodes = pd.read_csv(WORK / a.nodes)
head(f"1. {a.nodes}", nodes)
print("số dòng theo split x source:\n", pd.crosstab(nodes.split, nodes.source).to_string())
print("det_score của source=det: ", nodes[nodes.source == "det"].det_score.describe().round(4).to_dict())

# 2. build_training_samples với tham số của bản cuối (neg_ratio 1, far 33, soft 33)
t = time.time(); S = build_training_samples(a.nodes, 1.0, 33.0, 33.0); print(f"({time.time() - t:.1f}s)")
kind = pd.Series(np.where(S.gid >= 0, "GT", np.where(S.gid == -1, "nền", "mềm")), index=S.index, name="loại mẫu")
head("2. bảng mẫu build_training_samples", S)
for k in ("GT", "nền", "mềm"):
    print(f"   ví dụ mẫu {k}:\n", S[kind == k].head(2).to_string())
print("số mẫu theo loại x lớp:\n", pd.crosstab(S.label.map(NAMES), kind).reindex(CLASSES + ["nền"]).fillna(0).astype(int).to_string())
print("q của mẫu mềm:", S[kind == "mềm"].q.describe().round(3).to_dict())
W = sampling_weights(S, 1.0)
print("trọng số sampling_weights của mẫu mềm theo lớp:", {CLASSES[c]: round(float(W[((S.label == c) & (kind == "mềm")).to_numpy()][:1].sum()), 3) for c in range(8)})

# 3. pred_<oof>.csv và pred_<base>.csv (đầu vào node_selection)
for name, splits in ((a.oof, ["train"]), (a.base, ["val", "test"])):
    raw = pd.read_csv(PRED_DIR / f"pred_{name}.csv")
    head(f"3. pred_{name}.csv (toàn file)", raw, 3)
    print("số dòng theo split:", raw.split.value_counts().to_dict(), "| source_gt:", raw.source_gt.value_counts().to_dict())
    d = load_pred(name, splits)
    print(f"load_pred({name}, {splits}) -> {d.shape}; plab {d.plab.describe().round(3).to_dict()}")
    print("   joint_logp 2 dòng đầu (9 cột, exp tổng = 1):\n", np.round(joint_logp(d.head(2)), 3), "| tổng exp:", np.round(np.exp(joint_logp(d.head(2))).sum(1), 4))
    print("   norm_logp 1 dòng:", np.round(norm_logp(d.head(1)), 3), "| conf_of 2 dòng:", np.round(conf_of(d.head(2)), 3).tolist())
    d = d[d.det_score >= 0.01].reset_index(drop=True)
    keeper, Y = select_nodes(d, 16.0, 150)
    own = keeper == np.arange(len(d))
    per_img = pd.Series(own).groupby(d.image_filename.to_numpy()).sum()
    print(f"   select_nodes: {len(d)} detection -> {own.sum()} nút, {d.image_filename.nunique()} ảnh | nút/ảnh: trung vị {per_img.median():.0f}, max {per_img.max()} "
          f"| detection không vào nút (vượt 150 nút/ảnh): {(keeper < 0).mean():.2%} | thành viên/nút trung bình {(keeper >= 0).sum() / own.sum():.2f}")
    print("   nhãn nút Y:", pd.Series(Y[own]).map(NAMES).value_counts().to_dict())

# 4. keepers.csv / members.csv đã dùng khi train bản cuối
D = node_dir(a.save)
K = pd.read_csv(D / "keepers.csv"); M = pd.read_csv(D / "members.csv")
head(f"4. {D / 'keepers.csv'}", K)
print("số nút theo split:", K.split.value_counts().to_dict(), "| theo fold:", K.fold.value_counts().sort_index().to_dict())
print("nhãn Y theo split:\n", pd.crosstab(K.Y.map(NAMES), K.split).to_string())
head(f"   {D / 'members.csv'}", M)
print("thành viên / nút (val+test):", M.groupby("keeper").size().describe().round(2).to_dict())
print("\n=== DONE")
