"""BLOCK 11 — GIAI ĐOẠN 2: huấn luyện đồ thị cả ảnh trên node feature đã cache (chạy MỖI LẦN MỘT biến thể GNN).
- Sampler theo ẢNH (ảnh chứa nhiều nhãn hiếm được lấy nhiều hơn), mỗi bước = 1 ảnh = 1 đồ thị, cộng dồn gradient 4 ảnh.
- Loss: focal có trọng số theo nhãn (--class_weight_pow), chỉ tính trên node có nhãn (y >= 0); nút NILM chỉ giữ ngẫu nhiên 25% trong loss.
- Đánh giá in cả macro-F1 thô và bản đã cộng log(nilm_mult) vào logit NILM (giống s12).
- Mỗi lần lấy ảnh chọn ngẫu nhiên 1 biến thể flip/xoay (nếu đã cache nhiều biến thể): toạ độ node biến đổi cùng ảnh,
  đồ thị kNN và hướng cạnh được tính lại từ toạ độ đã biến đổi.
- 5-fold theo ảnh (cùng fold với giai đoạn 1); đánh giá OOF + hold-out (val chính thức, trung bình logit các fold).

Chạy:  python src/s11_stage2_train.py --gnn gatv2 --epochs 30
       python src/s11_stage2_train.py --gnn none --feat prob --epochs 30       (thí nghiệm cắt đầu vào: prob | emb | both)
       (--feat khác "both" thì file kết quả/mô hình có hậu tố -prob / -emb; run_inference.py chỉ dùng bản "both")
       python src/s11_stage2_train.py --gnn none --epochs 30        (baseline không GNN)
       python src/s11_stage2_train.py --all --epochs 30             (chạy lần lượt cả 5 biến thể + bảng so sánh)
Kết quả: preprocessed_data/pipeline_ver1/stage2/<gnn>_fold{f}.pt
         outputs/pipeline_ver1/s11_stage2/<gnn>_holdout_pred.csv  (dự đoán cho s12)  và  comparison.csv
"""
import argparse
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, recall_score

from config import WORK, OUT, N_FOLDS, NUM_CLASSES, NILM_ID, ID2CLASS, SEED
from s01_preprocess import dihedral_xy
from s09_graph import build_knn
from s10_gnn_models import GNNNet

NILM_KEEP = 0.25
K_NEIGHBORS = 8


def class_weights(meta_list, power):
    """Trọng số loss theo nhãn ~ (số node)^-power (power=0.5: giảm nhẹ ưu thế nhãn đông; 0 = không trọng số; 1 = cân bằng hoàn toàn).
    Số node NILM được nhân 0.25 vì chỉ 25% node NILM tham gia loss. Chuẩn hoá để trọng số trung bình theo node = 1."""
    cnt = np.zeros(NUM_CLASSES)
    for m in meta_list:
        cnt += np.bincount(m["y"][m["y"] >= 0], minlength=NUM_CLASSES)
    cnt[NILM_ID] *= NILM_KEEP
    w = np.maximum(cnt, 1) ** (-power)
    return torch.tensor(w / (w * cnt).sum() * cnt.sum(), dtype=torch.float32)


def weighted_focal(logits, y, w, gamma=2.0):
    logp = F.log_softmax(logits, -1).gather(1, y[:, None])[:, 0]
    return (w[y] * (-(1 - logp.exp()) ** gamma * logp)).mean()


def load_image_feats(d):
    """Danh sách file npz và (fold, nhãn từng ảnh) để dựng sampler."""
    files = sorted(d.glob("*.npz")); meta = []
    for p in files:
        z = np.load(p)
        meta.append(dict(file=p, fold=int(z["fold"]), y=z["y_label"], src=z["source"]))
    return meta


FEAT_DIM = {"prob": NUM_CLASSES, "emb": 1024, "both": 1024 + NUM_CLASSES}


def graph_inputs(z, v_idx, variants, k, device, feat="both"):
    """Một ảnh -> (x, nbr, nmask, ef) cho biến thể thứ v_idx trong danh sách đã cache.
    feat: 'prob' = chỉ xác suất OOF giai đoạn 1 (8 chiều); 'emb' = chỉ embedding UNI (1024); 'both' = cả hai."""
    v = int(variants[v_idx])
    xy = dihedral_xy(z["xy"], v)
    nbr, nmask, ef = build_knn(xy, k)
    parts = []
    if feat in ("emb", "both"):
        parts.append(torch.from_numpy(z["emb"][:, v_idx].astype(np.float32)))
    if feat in ("prob", "both"):
        parts.append(torch.from_numpy(z["prob"][:, v_idx]))
    return torch.cat(parts, 1).to(device), nbr.to(device), nmask.to(device), ef.to(device)


def image_weights(meta_list):
    """Trọng số ảnh = tổng (1 / số tế bào của nhãn) trên các node có nhãn -> ảnh nhiều nhãn hiếm được chọn nhiều hơn."""
    cnt = np.zeros(NUM_CLASSES)
    for m in meta_list:
        cnt += np.bincount(m["y"][m["y"] >= 0], minlength=NUM_CLASSES)
    w = np.array([sum(1.0 / cnt[c] for c in m["y"][m["y"] >= 0]) if (m["y"] >= 0).any() else 1e-6 for m in meta_list])
    return w / w.sum()


@torch.no_grad()
def predict_image(model, p, k, device, feat="both", all_variants=True):
    """Logit trung bình trên các biến thể đã cache (TTA). Trả logits (N, 8) numpy."""
    z = np.load(p); variants = z["variants"]
    outs = [model(*graph_inputs(z, i, variants, k, device, feat)).float().cpu() for i in (range(len(variants)) if all_variants else [0])]
    return torch.stack(outs).mean(0).numpy(), z


def evaluate(logits_list, zs, title, nilm_mult=1.0):
    """In macro-F1 của logit thô và của logit đã cộng log(nilm_mult) vào NILM (giống s12). Trả (f1, recall) của bản có bù NILM."""
    ys, lgs = [], []
    for lg, z in zip(logits_list, zs):
        m = (z["y_label"] >= 0) & (z["source"] == 0)       # chỉ node do detector tạo ra và có nhãn
        ys.append(z["y_label"][m]); lgs.append(lg[m])
    y, lg = np.concatenate(ys), np.concatenate(lgs)
    p_raw = lg.argmax(1)
    lg2 = lg.copy(); lg2[:, NILM_ID] += np.log(nilm_mult); p = lg2.argmax(1)
    f1_raw = f1_score(y, p_raw, average="macro")
    f1 = f1_score(y, p, average="macro"); rec = recall_score(y, p, average=None, labels=range(NUM_CLASSES), zero_division=0)
    print(f"[{title}] macro-F1 {f1:.3f} (thô {f1_raw:.3f}) | acc {(y == p).mean():.3f} | recall (NILM +log{nilm_mult:g}): " + ", ".join(f"{ID2CLASS[c]} {rec[c]:.2f}" for c in range(NUM_CLASSES)))
    return f1, rec


def stage1_baseline(meta, title="giai đoạn 1 (argmax xác suất OOF, không huấn luyện gì thêm)"):
    """Mốc tham chiếu: lấy thẳng argmax của xác suất giai đoạn 1 trên đúng các node mà s11 đánh giá."""
    for name, sel in (("OOF (các fold)", lambda m: m["fold"] >= 0), ("HOLD-OUT", lambda m: m["fold"] == -1)):
        ys, ps = [], []
        for m in meta:
            if not sel(m):
                continue
            z = np.load(m["file"]); k = (z["y_label"] >= 0) & (z["source"] == 0)
            ys.append(z["y_label"][k]); ps.append(z["prob"][k, 0].argmax(1))
        if ys:
            y, p = np.concatenate(ys), np.concatenate(ps)
            rec = recall_score(y, p, average=None, labels=range(NUM_CLASSES), zero_division=0)
            print(f"[MỐC {title} — {name}] macro-F1 {f1_score(y, p, average='macro'):.3f} | acc {(y == p).mean():.3f} | recall: "
                  + ", ".join(f"{ID2CLASS[c]} {rec[c]:.2f}" for c in range(NUM_CLASSES)))


def run(gnn, a):
    dev = "cuda"
    meta = load_image_feats(WORK / a.feats)
    sdir = WORK / "stage2"; sdir.mkdir(exist_ok=True)
    odir = OUT / "s11_stage2"; odir.mkdir(parents=True, exist_ok=True)
    holdout = [m for m in meta if m["fold"] == -1]
    tag = gnn if a.feat == "both" else f"{gnn}-{a.feat}"          # tên file kết quả/mô hình (both = tên cũ, tương thích run_inference)
    stage1_baseline(meta)
    results = {"gnn": gnn, "feat": a.feat, "folds": {}}
    oof_f1, ho_logits_sum, models = [], None, []
    for f in a.folds:
        torch.manual_seed(SEED + f); rng = np.random.default_rng(SEED + f)
        tr = [m for m in meta if m["fold"] not in (f, -1)]; va = [m for m in meta if m["fold"] == f]
        net = GNNNet(gnn, in_dim=FEAT_DIM[a.feat]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-2)
        w = image_weights(tr); steps = len(tr)
        cw = class_weights(tr, a.class_weight_pow).to(dev)
        for ep in range(a.epochs):
            net.train(); losses = []
            for s in range(steps):
                m = tr[rng.choice(len(tr), p=w)]
                z = np.load(m["file"]); variants = z["variants"]
                logits = net(*graph_inputs(z, int(rng.integers(len(variants))), variants, K_NEIGHBORS, dev, a.feat))
                y = torch.from_numpy(z["y_label"]).to(dev)
                keep = (y >= 0) & ~((y == NILM_ID) & (torch.rand(len(y), device=dev) > NILM_KEEP))   # chỉ giữ 25% node NILM
                if keep.sum() == 0:
                    continue
                loss = weighted_focal(logits[keep], y[keep], cw) / a.accum
                loss.backward(); losses.append(loss.item() * a.accum)
                if (s + 1) % a.accum == 0:
                    opt.step(); opt.zero_grad()
            if (ep + 1) % max(1, a.epochs // 5) == 0 or ep == a.epochs - 1:
                print(f"[{tag}] fold {f} epoch {ep + 1}/{a.epochs} loss {np.mean(losses):.4f}")
        torch.save(net.state_dict(), sdir / f"{tag}_fold{f}.pt"); models.append(net)
        net.eval()
        outs = [predict_image(net, m["file"], K_NEIGHBORS, dev, a.feat) for m in va]
        f1, rec = evaluate([o[0] for o in outs], [o[1] for o in outs], f"{tag} fold {f} OOF", a.nilm_mult)
        results["folds"][f] = dict(macro_f1=float(f1), recall={ID2CLASS[c]: float(rec[c]) for c in range(NUM_CLASSES)})
        oof_f1.append(f1)

    # hold-out: trung bình logit các fold
    if holdout:
        per = [[predict_image(net, m["file"], K_NEIGHBORS, dev, a.feat) for m in holdout] for net in models]
        avg = [np.mean([per[i][j][0] for i in range(len(models))], 0) for j in range(len(holdout))]
        zs = [per[0][j][1] for j in range(len(holdout))]
        f1, rec = evaluate(avg, zs, f"{tag} HOLD-OUT (trung bình {len(models)} fold)", a.nilm_mult)
        results.update(oof_macro_f1_mean=float(np.mean(oof_f1)), holdout_macro_f1=float(f1),
                       holdout_recall={ID2CLASS[c]: float(rec[c]) for c in range(NUM_CLASSES)})
        rows = []
        for lg, z, m in zip(avg, zs, holdout):
            name = m["file"].stem + ".png"
            for i in range(len(lg)):
                rows.append([name, z["xy"][i, 0], z["xy"][i, 1], z["det_score"][i], int(z["y_label"][i]), int(z["source"][i])] + lg[i].tolist())
        pd.DataFrame(rows, columns=["image_filename", "x", "y", "det_score", "y_label", "gt_added"] + [f"l{c}" for c in range(NUM_CLASSES)]
                     ).to_csv(odir / f"{tag}_holdout_pred.csv", index=False)
    json.dump(results, open(odir / f"{tag}_results.json", "w"), indent=1)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gnn", default="gatv2", choices=["none", "gcn", "sage", "gatv2", "edgeconv"])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--feats", default="node_feats")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--class_weight_pow", type=float, default=0.5, help="trọng số loss theo nhãn ~ n^-pow (0 = tắt, 1 = cân bằng hoàn toàn)")
    ap.add_argument("--nilm_mult", type=float, default=1.0, help="hệ số bù NILM khi đánh giá (cộng log vào logit NILM); 1 = không bù. Khi đã dùng trọng số nhãn thì bù thêm log 4 là quá tay")
    ap.add_argument("--feat", default="both", choices=["prob", "emb", "both"], help="đặc trưng đầu vào: xác suất giai đoạn 1 / embedding UNI / cả hai")
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    a = ap.parse_args()
    kinds = ["none", "gcn", "sage", "gatv2", "edgeconv"] if a.all else [a.gnn]
    res = [run(k, a) for k in kinds]
    if len(res) > 1:
        tab = pd.DataFrame([dict(gnn=r["gnn"], oof_macro_f1=r.get("oof_macro_f1_mean"), holdout_macro_f1=r.get("holdout_macro_f1")) for r in res])
        tab.to_csv(OUT / "s11_stage2" / "comparison.csv", index=False); print(tab.to_string(index=False))
