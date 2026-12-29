"""CHỌN NÚT TẾ BÀO  (hộp "Nút tế bào: gộp ≤ 16 px, ≤ 150 nút / ảnh" trong sơ đồ kiến trúc).

Detector đề xuất nhiều điểm sát nhau cho cùng một nhân. Gộp tham lam theo điểm  det_score^1.25 · p_tb:
điểm cao nhất của ảnh làm NÚT ĐẠI DIỆN, mọi điểm chưa gộp cách nó ≤ 16 px thành THÀNH VIÊN của nó; lặp lại, tối đa 150 nút / ảnh.

Vào:  pred_<oof>.csv  (nút train: detection RT-DETR + ý kiến v5 OOF)  và  pred_<base>.csv (nút val / test: điểm Co-DETR + ý kiến v5).
Ra:   <WORK>/t76/<save>/keepers.csv  node_id, image_filename, split, x, y, fold, Y   (train trước, rồi val / test; Y = nhãn nút, 8 = nền)
      <WORK>/t76/<save>/members.csv  node_id, keeper   (detection val / test -> nút đại diện của nó)

Chạy:  python -u src/stage2/stage_2a_uni2h_lora/node_selection.py --save ms_bgT1 --oof MS_bg_oofall --base MS_bgT1
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage2.stage_2a_uni2h_lora.prediction_files import BG, load_pred, node_dir   # noqa: E402


def select_nodes(d, merge_px=16.0, max_nodes=150):
    """d: bảng detection (image_filename, x, y, det_score, plab, y_label).
    Trả keeper (len(d)): vị trí dòng của nút đại diện (−1 = không vào nút nào) và Y: nhãn của nút (8 = nền)."""
    det, ptb = np.clip(d.det_score.to_numpy(), 1e-6, 1), np.clip(d.plab.to_numpy(), 1e-6, 1)
    score = det ** 1.25 * ptb
    xy = d[["x", "y"]].to_numpy()
    keeper = np.full(len(d), -1, np.int64)
    for _, rows in d.groupby("image_filename", sort=False).indices.items():
        order = rows[np.argsort(-score[rows])]                                       # điểm cao trước
        tree = cKDTree(xy[order]); done = np.zeros(len(order), bool); n_nodes = 0
        for p in range(len(order)):
            if done[p]:
                continue
            if n_nodes >= max_nodes:
                break
            members = [m for m in tree.query_ball_point(xy[order[p]], merge_px) if not done[m]]
            done[members] = True; keeper[order[members]] = order[p]; n_nodes += 1

    # Nhãn của nút: thành viên có nhãn và điểm cao hơn ghi đè; nút tự ghép được GT thì giữ nhãn của chính nó.
    y = d.y_label.to_numpy().astype(np.int64)
    Y = np.full(len(d), BG, np.int64)
    labeled = np.flatnonzero((y >= 0) & (keeper >= 0))
    labeled = labeled[np.argsort(score[labeled])]
    for i in labeled:
        Y[keeper[i]] = y[i]
    own = labeled[keeper[labeled] == labeled]
    Y[own] = y[own]
    return keeper, Y


def write_node_tables(save, oof, base, splits=("val", "test"), min_det=0.01, merge_px=16.0, max_nodes=150):
    """Tạo keepers.csv + members.csv (xem đầu file). Bỏ qua nếu keepers.csv đã có."""
    D = node_dir(save); D.mkdir(parents=True, exist_ok=True)
    if (D / "keepers.csv").exists():
        print(f"{D / 'keepers.csv'} đã có, bỏ qua", flush=True)
        return pd.read_csv(D / "keepers.csv")
    train_det = load_pred(oof, ["train"]); train_det = train_det[train_det.det_score >= min_det].reset_index(drop=True)
    eval_det = load_pred(base, list(splits)); eval_det = eval_det[eval_det.det_score >= min_det].reset_index(drop=True)
    tables = []
    for d, tag in ((train_det, "train"), (eval_det, "eval")):
        keeper, Y = select_nodes(d, merge_px, max_nodes)
        own = np.flatnonzero(keeper == np.arange(len(d)))                            # dòng nào là nút đại diện của chính nó
        k = d.iloc[own][["node_id", "image_filename", "split", "x", "y"]].copy()
        k["fold"] = pd.to_numeric(d.fold, errors="coerce").fillna(-1).astype(int).to_numpy()[own] if "fold" in d else -1
        k["Y"] = Y[own]; tables.append(k)
        print(f"{tag}: {len(d)} detection -> {len(own)} nút, {d.image_filename.nunique()} ảnh | nút có nhãn {np.mean(Y[own] != BG):.1%} "
              f"| detection trong nhóm {np.mean(keeper >= 0):.1%}", flush=True)
        if tag == "eval":
            m = keeper >= 0
            pd.DataFrame(dict(node_id=d.node_id.to_numpy()[m], keeper=d.node_id.to_numpy()[keeper[m]])).to_csv(D / "members.csv", index=False)
    K = pd.concat(tables, ignore_index=True); K.to_csv(D / "keepers.csv", index=False)
    print(f"-> {D / 'keepers.csv'}, {D / 'members.csv'}", flush=True)
    return K


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default="ms_bgT1"); ap.add_argument("--oof", default="MS_bg_oofall"); ap.add_argument("--base", default="MS_bgT1")
    ap.add_argument("--splits", nargs="+", default=["val", "test"]); ap.add_argument("--min_det", type=float, default=0.01)
    ap.add_argument("--merge_px", type=float, default=16.0); ap.add_argument("--max_nodes", type=int, default=150)
    a = ap.parse_args()
    write_node_tables(a.save, a.oof, a.base, a.splits, a.min_det, a.merge_px, a.max_nodes)
