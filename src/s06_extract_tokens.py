"""BLOCK 6 — Trích token backbone (freeze) cho các tế bào CÓ NHÃN (y >= 0), dùng huấn luyện giai đoạn 1.
Mỗi hàng cache = (tế bào, biến thể). Nhãn hiếm (< RARE_THRESH tế bào) trong tập train được cache đủ 8 biến thể
flip/xoay; các nhãn còn lại và toàn bộ ảnh val hold-out chỉ biến thể 0.
Token: 7x7 = 49 token mỗi crop (hẹp và rộng) + mask token hợp lệ (pad ngoài rìa ảnh).

Chạy:  python src/s06_extract_tokens.py                        (toàn bộ, ~vài chục phút)
       python src/s06_extract_tokens.py --nodes_csv nodes_limit.csv --out_name stage1_limit   (thử nhỏ)
Kết quả: preprocessed_data/pipeline_ver1/<out_name>/{narrow_tok.npy, wide_tok.npy, narrow_valid.npy, wide_valid.npy, index.csv}
"""
import argparse
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from config import WORK, GRID, EMB_DIM, RARE_THRESH, ID2CLASS, load_image
from s01_preprocess import stainnet_normalize, dihedral_img
from s04_crops import make_crops, to_vit_input, token_valid
from s05_backbone import load_uni, embed


def plan_rows(nodes):
    """Danh sách (node_id, variant) cần cache."""
    lab = nodes[nodes.y_label >= 0]
    n_train = lab[lab.split == "train"].y_label.value_counts()
    rows = []
    for r in lab.itertuples():
        rare = r.split == "train" and n_train.get(r.y_label, 0) < RARE_THRESH
        for v in (range(8) if rare else [0]):
            rows.append((r.node_id, v))
    return pd.DataFrame(rows, columns=["node_id", "variant"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes_csv", default="nodes.csv")
    ap.add_argument("--out_name", default="stage1_tokens")
    ap.add_argument("--limit_images", type=int, default=0)
    a = ap.parse_args()

    nodes = pd.read_csv(WORK / a.nodes_csv)
    if a.limit_images:
        nodes = nodes[nodes.image_filename.isin(sorted(nodes.image_filename.unique())[:a.limit_images])]
    plan = plan_rows(nodes).merge(nodes, on="node_id").sort_values(["image_filename", "node_id", "variant"]).reset_index(drop=True)
    plan["row"] = np.arange(len(plan))
    R, T = len(plan), GRID * GRID
    print(f"{R} hàng cache ({plan.variant.eq(0).sum()} tế bào, còn lại là biến thể thêm cho nhãn hiếm)")
    print(plan.groupby("y_label").size().rename(index=ID2CLASS).to_dict())

    out = WORK / a.out_name; out.mkdir(parents=True, exist_ok=True)
    nt = np.lib.format.open_memmap(out / "narrow_tok.npy", "w+", np.float16, (R, T, EMB_DIM))
    wt = np.lib.format.open_memmap(out / "wide_tok.npy", "w+", np.float16, (R, T, EMB_DIM))
    nvld = np.zeros((R, T), bool); wvld = np.zeros((R, T), bool)

    model = load_uni()
    for f, g in tqdm(plan.groupby("image_filename", sort=True), total=plan.image_filename.nunique()):
        img = stainnet_normalize(load_image(f))
        cells = g.drop_duplicates("node_id")
        nar, wide, nv, wv = make_crops(img, cells[["x", "y"]].to_numpy())
        pos = {nid: i for i, nid in enumerate(cells.node_id)}
        N, W, NV, WV = [], [], [], []
        for r in g.itertuples():
            i, k = pos[r.node_id], r.variant
            N.append(to_vit_input(dihedral_img(nar[i], k))); W.append(to_vit_input(dihedral_img(wide[i], k)))
            NV.append(token_valid(dihedral_img(nv[i][..., None], k)[..., 0])); WV.append(token_valid(dihedral_img(wv[i][..., None], k)[..., 0]))
        _, tn = embed(model, np.stack(N)); _, tw = embed(model, np.stack(W))
        rows = g.row.to_numpy()
        nt[rows[0]:rows[-1] + 1] = tn.numpy(); wt[rows[0]:rows[-1] + 1] = tw.numpy()
        nvld[rows] = np.stack(NV); wvld[rows] = np.stack(WV)
    nt.flush(); wt.flush()
    np.save(out / "narrow_valid.npy", nvld); np.save(out / "wide_valid.npy", wvld)
    plan.rename(columns={"y_label": "label"})[["row", "node_id", "image_filename", "split", "fold", "label", "variant"]].to_csv(out / "index.csv", index=False)
    print("Đã lưu", out, "| kích thước:", round((nt.nbytes + wt.nbytes) / 1e9, 2), "GB")
