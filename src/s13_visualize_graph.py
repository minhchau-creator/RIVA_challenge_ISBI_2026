"""BLOCK 13 — Trực quan hoá đồ thị kNN mà GNN nhìn thấy + kiểm tra hàng xóm có mang thông tin nhãn hay không.

Chạy:  python src/s13_visualize_graph.py --image HSIL_1_18.png
       python src/s13_visualize_graph.py --image HSIL_1_18.png --gnn none gcn gatv2     (so dự đoán đúng/sai trên cùng ảnh)
       python src/s13_visualize_graph.py --image HSIL_1_18.png --node 12                 (zoom vào 1 node: index trong ảnh)
       python src/s13_visualize_graph.py --stats_only --n_images 300                     (chỉ in thống kê cạnh trên nhiều ảnh)
Kết quả: outputs/pipeline_ver1/s13_graph/<ảnh>_graph.png  (cả ảnh: node và cạnh kNN)
         outputs/pipeline_ver1/s13_graph/<ảnh>_node.png   (zoom vào 1 tế bào và k hàng xóm của nó, kèm khoảng cách)
         outputs/pipeline_ver1/s13_graph/<ảnh>_pred.png   (nếu có --gnn: đúng/sai của từng mô hình)
Thống kê in ra:
  - khoảng cách tới hàng xóm, tỉ lệ cạnh < 15 px (nghi là detection trùng lặp cùng một tế bào)
  - tỉ lệ hàng xóm có nhãn
  - độ đồng nhãn của cạnh (homophily): 2 đầu cạnh cùng nhãn, so với mức ngẫu nhiên. Nếu ≈ ngẫu nhiên thì GNN không có gì để học từ hàng xóm.
"""
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from config import WORK, OUT, ID2CLASS, NUM_CLASSES, MATCH_PX, load_image
from s09_graph import build_knn
from s10_gnn_models import GNNNet

CMAP = plt.get_cmap("tab10")


def color_of(lab):
    return "lightgray" if lab < 0 else CMAP(int(lab))


def edges_of(xy, k):
    nbr, nmask, _ = build_knn(xy, k)
    nbr, m = nbr.numpy(), nmask.numpy()
    i = np.repeat(np.arange(len(xy))[:, None], k, axis=1)[m]
    return i, nbr[m]


def edge_stats(xy, y, k):
    i, j = edges_of(xy, k)
    d = np.linalg.norm(xy[i] - xy[j], axis=1)
    both = (y[i] >= 0) & (y[j] >= 0)
    return d, (y[j] >= 0), both, (y[i][both] == y[j][both])


def print_stats(d, nb_labeled, both, same, y_all, title):
    lab = y_all[y_all >= 0]
    p = np.bincount(lab, minlength=NUM_CLASSES) / max(1, len(lab))
    rand = float((p ** 2).sum())                     # xác suất 2 node có nhãn cùng nhãn nếu ghép ngẫu nhiên
    h = same.mean() if len(same) else float("nan")
    print(f"[{title}] {len(d)} cạnh | khoảng cách hàng xóm (px): trung vị {np.median(d):.0f}, p10 {np.percentile(d, 10):.0f}, p90 {np.percentile(d, 90):.0f}")
    print(f"   cạnh < {MATCH_PX}px (nghi trùng lặp): {100 * (d < MATCH_PX).mean():.1f}% | hàng xóm có nhãn: {100 * nb_labeled.mean():.1f}%")
    print(f"   cạnh nối 2 node CÓ NHÃN: {int(both.sum())} | cùng nhãn: {100 * h:.1f}% | mức ngẫu nhiên: {100 * rand:.1f}% | lift {h / rand:.2f}x")


def load_feats(feats_dir, name):
    z = np.load(WORK / feats_dir / (name[:-4] + ".npz"))
    return z


def predict_kinds(z, kinds, k, dev):
    """Dự đoán của từng kiểu GNN (mô hình của fold chứa ảnh; ảnh hold-out dùng fold 0)."""
    from s11_stage2_train import graph_inputs
    fold = int(z["fold"]); f = fold if fold >= 0 else 0
    out = {}
    for kind in kinds:
        p = WORK / "stage2" / f"{kind}_fold{f}.pt"
        if not p.exists():
            print("Không thấy", p); continue
        net = GNNNet(kind).to(dev); net.load_state_dict(torch.load(p, map_location=dev)); net.eval()
        with torch.no_grad():
            out[kind] = net(*graph_inputs(z, 0, z["variants"], k, dev, "both")).argmax(1).cpu().numpy()
    return out, f, fold


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="")
    ap.add_argument("--feats", default="node_feats")
    ap.add_argument("--k", type=int, default=8, help="phải bằng K_NEIGHBORS của s11 (8) nếu dùng --gnn")
    ap.add_argument("--node", type=int, default=-1, help="index node để zoom (mặc định: node có nhãn hiếm nhất trong ảnh)")
    ap.add_argument("--gnn", nargs="*", default=[])
    ap.add_argument("--stats_only", action="store_true")
    ap.add_argument("--n_images", type=int, default=300)
    a = ap.parse_args()
    d_out = OUT / "s13_graph"; d_out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- thống kê tổng hợp trên nhiều ảnh train ----
    files = sorted((WORK / a.feats).glob("*.npz"))[::max(1, len(list((WORK / a.feats).glob("*.npz"))) // a.n_images)]
    D, NL, B, S, Y = [], [], [], [], []
    for p in files:
        z = np.load(p)
        if int(z["fold"]) < 0:
            continue
        d, nl, b, s = edge_stats(z["xy"], z["y_label"], a.k)
        D.append(d); NL.append(nl); B.append(b); S.append(s); Y.append(z["y_label"])
    if D:
        print_stats(np.concatenate(D), np.concatenate(NL), np.concatenate(B), np.concatenate(S), np.concatenate(Y),
                    f"TỔNG HỢP {len(D)} ảnh train, k={a.k}")
    if a.stats_only or not a.image:
        raise SystemExit

    # ---- một ảnh ----
    z = load_feats(a.feats, a.image)
    xy, y, src = z["xy"], z["y_label"], z["source"]
    img = load_image(a.image)
    d, nl, b, s = edge_stats(xy, y, a.k)
    print_stats(d, nl, b, s, y, f"{a.image}: {len(xy)} node")

    i, j = edges_of(xy, a.k)
    fig, ax = plt.subplots(figsize=(11, 11)); ax.imshow(img, alpha=0.65)
    ax.add_collection(LineCollection(np.stack([xy[i], xy[j]], axis=1), colors="k", linewidths=0.35, alpha=0.5))
    un = y < 0
    ax.scatter(xy[un, 0], xy[un, 1], s=10, c="lightgray", edgecolors="k", linewidths=0.2, zorder=3, label="không nhãn (-1)")
    for c in sorted(set(y[y >= 0].tolist())):
        m = y == c
        ax.scatter(xy[m, 0], xy[m, 1], s=70, color=color_of(c), edgecolors="k", linewidths=0.8, zorder=4, label=f"{ID2CLASS[c]} ({int(m.sum())})")
    ax.legend(fontsize=8, loc="upper right"); ax.set_title(f"{a.image}: {len(xy)} node, kNN k={a.k} (mỗi node nối tới {a.k} node gần nhất)"); ax.axis("off")
    plt.savefig(d_out / f"{a.image[:-4]}_graph.png", dpi=85, bbox_inches="tight"); plt.close()

    # ---- zoom vào 1 node ----
    if a.node >= 0:
        n0 = a.node
    else:
        lab_idx = np.where(y >= 0)[0]
        cnt = np.bincount(y[y >= 0], minlength=NUM_CLASSES)
        n0 = int(lab_idx[np.argmin(cnt[y[lab_idx]])]) if len(lab_idx) else 0      # nhãn hiếm nhất trong ảnh
    nbr, nmask, _ = build_knn(xy, a.k)
    nb = nbr[n0][nmask[n0]].numpy()
    R = 220
    fig, ax = plt.subplots(figsize=(8, 8)); ax.imshow(img)
    ax.set_xlim(xy[n0, 0] - R, xy[n0, 0] + R); ax.set_ylim(xy[n0, 1] + R, xy[n0, 1] - R)
    ax.scatter(*xy[n0], s=380, facecolors="none", edgecolors="red", linewidths=2.5, zorder=5)
    print(f"\nNode {n0}: nhãn {ID2CLASS.get(int(y[n0]), '-1 (không nhãn)')} | hàng xóm (khoảng cách px, nhãn, xác suất dự đoán lớn nhất của giai đoạn 1):")
    for r, q in enumerate(nb):
        dist = float(np.linalg.norm(xy[n0] - xy[q]))
        ax.plot([xy[n0, 0], xy[q, 0]], [xy[n0, 1], xy[q, 1]], c="yellow", lw=1.2, zorder=3)
        ax.scatter(*xy[q], s=120, color=color_of(int(y[q])), edgecolors="k", zorder=4)
        ax.text(xy[q, 0] + 6, xy[q, 1] - 6, f"{dist:.0f}px", fontsize=8, color="white", bbox=dict(facecolor="black", alpha=0.5, pad=1))
        pr = z["prob"][q, 0]
        print(f"   #{r} node {q}: {dist:5.1f}px | nhãn {ID2CLASS.get(int(y[q]), '-1')} | dự đoán GĐ1 {ID2CLASS[int(pr.argmax())]} ({pr.max():.2f})" + ("  <-- gần như trùng vị trí" if dist < MATCH_PX else ""))
    ax.set_title(f"Node {n0} ({ID2CLASS.get(int(y[n0]), 'không nhãn')}) và {len(nb)} hàng xóm"); ax.axis("off")
    plt.savefig(d_out / f"{a.image[:-4]}_node.png", dpi=85, bbox_inches="tight"); plt.close()

    # ---- đúng/sai của từng mô hình ----
    if a.gnn:
        preds, f_used, fold = predict_kinds(z, a.gnn, a.k, dev)
        lab = (y >= 0) & (src == 0)
        fig, axes = plt.subplots(1, len(preds), figsize=(9 * len(preds), 9), squeeze=False)
        for ax, (kind, p) in zip(axes[0], preds.items()):
            ax.imshow(img, alpha=0.6)
            ok = lab & (p == y); bad = lab & (p != y)
            ax.scatter(xy[ok, 0], xy[ok, 1], s=90, c="limegreen", edgecolors="k", label=f"đúng ({int(ok.sum())})", zorder=4)
            ax.scatter(xy[bad, 0], xy[bad, 1], s=90, c="red", edgecolors="k", label=f"sai ({int(bad.sum())})", zorder=4)
            ax.scatter(xy[~lab, 0], xy[~lab, 1], s=6, c="lightgray", zorder=3)
            ax.set_title(f"{kind}: chính xác {ok.sum() / max(1, lab.sum()):.2f} trên {int(lab.sum())} tế bào có nhãn\n(mô hình fold {f_used}{' (ảnh hold-out, dùng fold 0)' if fold < 0 else ''})")
            ax.legend(fontsize=8); ax.axis("off")
        plt.tight_layout(); plt.savefig(d_out / f"{a.image[:-4]}_pred.png", dpi=75, bbox_inches="tight"); plt.close()
    print("\nĐã lưu hình vào", d_out)
