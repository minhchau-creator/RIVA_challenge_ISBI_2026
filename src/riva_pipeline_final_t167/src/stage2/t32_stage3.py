"""TẦNG 3 · train 5-fold (theo slide) -> xác suất OUT-OF-FOLD cho tế bào train, trung bình 5 model cho hold-out (val chính thức).
- Train trên token đã cache (t21). ResNet-18 (xám + FFT) được train CHUNG với cross-attention TRONG từng fold (không rò rỉ nhãn sang OOF).
- Sampler cân bằng theo nhãn: mỗi batch lấy --n_per_class tế bào cho mỗi nhãn (mặc định 50 -> batch 400).
- Mỗi fold chọn epoch có macro-F1 cao nhất trên fold giữ lại.

Chạy:  python -u src/stage2/t32_stage3.py --epochs 15
Thử nhỏ:  --device cpu --epochs 1 --n_batches 2 --n_per_class 4 --folds 0 --no_pretrained
Ablation train lại: RIVA3_ST3=stage3_no_ctx python -u src/stage2/t32_stage3.py --drop ctx
Kết quả: <RIVA3_WORK>/stage3/{fold{f}.pt, oof.csv}, <RIVA3_OUT>/t32_stage3/report.csv (thư mục khác stage3 -> t32_<tên>)
"""
# THƯ VIỆN (train tầng 3 của bản cũ; bản cuối chỉ mượn hàm chấm F1)
import argparse
import os
import json

import numpy as np
import pandas as pd
import torch

from config import WORK, OUT, N_FOLDS, SEED, CLASSES, BG_ID
from t31_fusion import FusionNet, focal_ordinal_loss, class_weights, macro_f1, N_CLS

TOK = WORK / os.environ.get("RIVA3_TOK", "tokens")
ST3 = WORK / os.environ.get("RIVA3_ST3", "stage3")
KEYS = ("tok_n", "val_n", "tok_c", "val_c", "tok_x", "val_x", "crop128")


# Mở đặc trưng đã lưu.
def open_cache():
    arr = {k: np.load(TOK / f"{k}.npy", mmap_mode="r") for k in KEYS}
    return arr, pd.read_csv(TOK / "index.csv"), json.loads((TOK / "meta.json").read_text())


# Lấy một lô đặc trưng.
def fetch(arr, rows, dev):
    rows = np.sort(rows)
    out = []
    for k in KEYS:
        t = torch.from_numpy(np.ascontiguousarray(arr[k][rows])).to(dev)
        out.append(t.float() if t.dtype == torch.float16 else t)
    return rows, out


# Dự đoán theo lô.
@torch.no_grad()
def predict(net, arr, rows, dev, n_out=N_CLS, bs=512):
    net.eval()
    L, O = np.zeros((len(rows), n_out), np.float32), np.zeros(len(rows), np.float32)
    order = np.argsort(rows)
    for i in range(0, len(rows), bs):
        sel = order[i:i + bs]
        r, inp = fetch(arr, rows[sel], dev)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            _, lg, od = net(*inp)
        back = np.searchsorted(r, rows[sel])                        # fetch sắp xếp lại hàng -> trả về đúng thứ tự
        L[sel] = lg.float().cpu().numpy()[back]; O[sel] = od.float().cpu().numpy()[back]
    return L, O


# AUC phân biệt tế bào và nền.
def label_auc(y, L):
    """AUC phân biệt tế bào có nhãn / 'không nhãn' bằng p_lab = 1 - p(không nhãn)."""
    from sklearn.metrics import roc_auc_score
    if L.shape[1] <= BG_ID or len(np.unique(y >= BG_ID)) < 2:
        return float("nan")
    p = torch.softmax(torch.from_numpy(L), 1).numpy()
    return float(roc_auc_score(y < BG_ID, 1 - p[:, BG_ID]))


# F1 trên tế bào có nhãn.
def labeled_f1(y, L):
    """macro-F1 8 lớp trên tế bào CÓ NHÃN, dự đoán = argmax trong 8 lớp (bỏ cột 'không nhãn')."""
    m = y < BG_ID
    return macro_f1(y[m], L[m][:, :N_CLS].argmax(1))


# Train 5 fold.
def main(a):
    rng = np.random.default_rng(SEED); torch.manual_seed(SEED)
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    arr, idx, meta = open_cache()
    tr_all = idx[idx.fold >= 0]
    ho = idx[(idx.fold == -1) & (idx.variant == 0)]
    n_out = N_CLS + 1 if (idx.label == BG_ID).any() else N_CLS
    print(f"{n_out} lớp đầu ra" + (" (8 nhãn + 'không nhãn')" if n_out > N_CLS else ""))
    cw = class_weights(tr_all[tr_all.variant == 0].label.to_numpy(), a.class_weight_pow, n_out).to(dev)
    ST3.mkdir(parents=True, exist_ok=True)
    oof_parts, ho_logits, rep = [], [], []
    for f in (a.folds or range(N_FOLDS)):
        tr = tr_all[tr_all.fold != f]; va = tr_all[(tr_all.fold == f) & (tr_all.variant == 0)]
        if len(va) == 0 or len(tr) == 0:
            continue
        by_cls = {c: g.row.to_numpy() for c, g in tr.groupby("label")}
        net = FusionNet(meta["D"], d=a.d, layers=a.layers, grid=meta["grid"], pretrained_cnn=not a.no_pretrained, n_out=n_out,
                        drop_src=a.drop).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * a.n_batches, pct_start=0.1)
        scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
        best, best_state = -1, None
        for ep in range(a.epochs):
            net.train(); tot = 0
            for _ in range(a.n_batches):
                rows = np.concatenate([rng.choice(r, a.n_per_class, replace=len(r) < a.n_per_class) for r in by_cls.values()])
                r, inp = fetch(arr, rows, dev)
                y = torch.as_tensor(idx.label.to_numpy()[r], device=dev)          # idx.row == vị trí hàng
                with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                    _, lg, od = net(*inp)
                loss = focal_ordinal_loss(lg, od, y, cw, ord_w=a.ord_w)
                opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
                tot += loss.item()
            L, _ = predict(net, arr, va.row.to_numpy(), dev, n_out)
            yv = va.label.to_numpy()
            f1 = macro_f1(yv, L.argmax(1))                         # chọn epoch: macro-F1 trên mọi lớp đầu ra (gồm 'không nhãn')
            print(f"fold {f} ep {ep + 1:2d} loss {tot / a.n_batches:.3f} | macro-F1 {f1:.3f} | macro-F1 8 nhãn {labeled_f1(yv, L):.3f} | AUC có nhãn {label_auc(yv, L):.3f}")
            if f1 > best:
                best, best_state = f1, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_state)
        torch.save(dict(state=best_state, D=meta["D"], d=a.d, layers=a.layers, grid=meta["grid"], f1=best, n_out=n_out,
                        drop_src=list(a.drop)), ST3 / f"fold{f}.pt")
        L, O = predict(net, arr, va.row.to_numpy(), dev, n_out)
        oof_parts.append(pd.DataFrame(dict(node_id=va.node_id.to_numpy(), fold=f, label=va.label.to_numpy(), ord=O))
                         .join(pd.DataFrame(L, columns=[f"logit_{c}" for c in range(n_out)])))
        if len(ho):
            ho_logits.append(predict(net, arr, ho.row.to_numpy(), dev, n_out))
        rep.append(dict(fold=f, macro_f1=best))
    assert oof_parts, "không fold nào có đủ dữ liệu train + giữ lại (tập token quá nhỏ?)"
    oof = pd.concat(oof_parts, ignore_index=True)
    if ho_logits:                                                   # hold-out: trung bình XÁC SUẤT 5 model -> log
        P = np.mean([torch.softmax(torch.from_numpy(l), 1).numpy() for l, _ in ho_logits], 0)
        hdf = pd.DataFrame(dict(node_id=ho.node_id.to_numpy(), fold=-1, label=ho.label.to_numpy(), ord=np.mean([o for _, o in ho_logits], 0)))
        oof = pd.concat([oof, hdf.join(pd.DataFrame(np.log(P + 1e-8), columns=[f"logit_{c}" for c in range(n_out)]))], ignore_index=True)
    oof.to_csv(ST3 / "oof.csv", index=False, float_format="%.5f")
    lg = oof[[f"logit_{c}" for c in range(n_out)]].to_numpy()
    names = CLASSES + ["không nhãn"]
    for name, m in (("OOF (train)", oof.fold >= 0), ("hold-out (val)", oof.fold == -1)):
        if m.any():
            y = oof.label[m].to_numpy(); L = lg[m.to_numpy()]; lab = y < BG_ID
            p8 = L[:, :N_CLS].argmax(1)
            per = {names[c]: round(float(np.mean(p8[y == c] == c)), 3) for c in range(N_CLS) if (y == c).any()}
            f8, auc = labeled_f1(y, L), label_auc(y, L)
            print(f"{name}: macro-F1 8 nhãn {f8:.3f} | acc {np.mean(p8[lab] == y[lab]):.3f} | AUC có nhãn / không nhãn {auc:.3f} | recall theo nhãn {per}")
            rep.append(dict(fold=name, macro_f1_8=f8, acc=float(np.mean(p8[lab] == y[lab])), auc_label=auc))
    d = OUT / ("t32_stage3" if ST3.name == "stage3" else f"t32_{ST3.name}"); d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rep).to_csv(d / "report.csv", index=False)
    print("->", ST3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--n_batches", type=int, default=60)
    ap.add_argument("--n_per_class", type=int, default=50); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05); ap.add_argument("--d", type=int, default=384); ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--ord_w", type=float, default=0.5); ap.add_argument("--class_weight_pow", type=float, default=0.5)
    ap.add_argument("--folds", type=int, nargs="*", default=[]); ap.add_argument("--device", default="cuda")
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--drop", nargs="*", default=[], choices=["nuc", "cell", "ctx", "fft"], help="ablation: bỏ hẳn các nguồn này")
    main(ap.parse_args())
