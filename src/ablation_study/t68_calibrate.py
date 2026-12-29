"""v6 · hướng 1 — HIỆU CHỈNH XÁC SUẤT THEO TỪNG LỚP, học trên dự đoán OUT-OF-FOLD của tập TRAIN (không học trên val).
Mở rộng bước chỉnh logit τ (t51 --la_tau, 1 tham số chung) thành tham số riêng cho từng lớp, trên logit L = log p(lớp | tế bào) của v5:
  prior    L' = L + b                      (8 tham số: "tần suất lớp" học từ dữ liệu, thay cho log tần suất cố định của τ = 1)
  tb       L' = L / T + b                  (1 + 8: thêm nhiệt độ chung, sửa tự tin quá mức)
  vector   L' = W ⊙ L + b                  (8 + 8: vector scaling, Guo et al., ICML 2017)
  la1      L' = L + log tần suất train      (= t51 --la_tau 1, mốc so sánh, không học)
Fit = cực tiểu NLL trên detection train đã ghép GT (dự đoán bởi model fold CHƯA thấy ảnh, t62 --predict --oof) + phạt L2 nhẹ về đồng nhất.
Báo cáo trung thực: (i) CV theo fold trên train (fit trên 4 fold, đo trên fold còn lại); (ii) fit trên toàn train, đo trên val.
Chỉ số: NLL, accuracy, macro-F1, ECE, tỉ lệ đoán từng lớp so với tỉ lệ thật.

Chạy:  python -u src/t62_mslora.py --save ms_bg --predict --oof --pred_name MS_bg_oof --splits train
       python src/ablation_study/t68_calibrate.py --oof MS_bg_oof --base MS_bg --name ms_bg
       python src/t51_submit.py --preds MS_bg ... --calib_file <RIVA3_WORK>/calib/ms_bg.json --calib none la1 prior tb vector --la_tau 0
Kết quả: <RIVA3_WORK>/calib/<name>.json, <RIVA3_OUT>/t68_calibrate/<name>_report.csv
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from config import WORK, OUT, ANN_DIR, CLASSES, N_FOLDS

N = len(CLASSES)
VARIANTS = ("la1", "prior", "tb", "vector")


def load(name, split):
    d = pd.read_csv(WORK / "stage4" / f"pred_{name}.csv")
    d = d[(d.split == split) & (~d.source_gt.astype(bool)) & (d.y_label >= 0)].reset_index(drop=True)
    L = d[[f"logit_{c}" for c in range(N)]].to_numpy(np.float64)
    L = L - np.log(np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True)) - L.max(1, keepdims=True)   # log-softmax lại cho chắc
    return d, L, d.y_label.to_numpy().astype(int)


def apply(L, p):
    """p: dict W (8,), b (8,) -> logit đã hiệu chỉnh."""
    return np.asarray(p["W"])[None] * L + np.asarray(p["b"])[None]


def fit(L, y, kind, prior, reg=1e-3, w=None):
    if kind == "la1":
        return dict(W=[1.0] * N, b=np.log(prior).tolist())
    Lt, yt = torch.as_tensor(L), torch.as_tensor(y)
    wt = torch.ones(len(y), dtype=torch.float64) if w is None else torch.as_tensor(w, dtype=torch.float64)
    b = torch.zeros(N, dtype=torch.float64, requires_grad=True)
    lw = torch.zeros(N if kind == "vector" else 1, dtype=torch.float64, requires_grad=(kind != "prior"))  # W = exp(lw) > 0
    params = [b] + ([lw] if kind != "prior" else [])
    opt = torch.optim.LBFGS(params, lr=0.5, max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = torch.exp(lw) * Lt + b
        loss = (torch.nn.functional.cross_entropy(z, yt, reduction="none") * wt).sum() / wt.sum()
        loss = loss + reg * ((lw ** 2).sum() + (b - b.mean()).pow(2).sum())
        loss.backward()
        return loss
    opt.step(closure)
    W = torch.exp(lw).detach().numpy()
    W = np.repeat(W, N) if len(W) == 1 else W
    bb = b.detach().numpy(); bb = bb - bb.mean()                           # chỉ hiệu số giữa các lớp có nghĩa
    return dict(W=W.tolist(), b=bb.tolist())


def metrics(L, y):
    P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    yp = P.argmax(1)
    nll = float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None)).mean())
    f1 = []
    for c in range(N):
        tp = ((yp == c) & (y == c)).sum(); fp = ((yp == c) & (y != c)).sum(); fn = ((yp != c) & (y == c)).sum()
        if (y == c).any():
            f1.append(2 * tp / max(1, 2 * tp + fp + fn))
    conf, ok = P.max(1), (yp == y).astype(float)
    ece = sum(abs(conf[m].mean() - ok[m].mean()) * m.mean() for lo in np.linspace(0, .9, 10) if (m := (conf > lo) & (conf <= lo + .1)).any())
    return dict(nll=nll, acc=float(ok.mean()), macro_f1=float(np.mean(f1)), ece=float(ece),
                **{f"pred_{c}": float((yp == i).mean()) for i, c in enumerate(CLASSES)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", default="MS_bg_oof", help="stage4/pred_<tên>.csv có split train dự đoán OOF (t62 --oof)")
    ap.add_argument("--base", default="MS_bg", help="stage4/pred_<tên>.csv có split val (để đo)")
    ap.add_argument("--name", default="ms_bg"); ap.add_argument("--reg", type=float, default=1e-3)
    a = ap.parse_args()
    ann = pd.read_csv(ANN_DIR / "train.csv")
    prior = np.bincount(ann["class"].astype(int), minlength=N).astype(float); prior /= prior.sum()
    dtr, Ltr, ytr = load(a.oof, "train")
    dva, Lva, yva = load(a.base, "val")
    print(f"train OOF: {len(ytr)} detection đã ghép GT ({dtr.image_filename.nunique()} ảnh) | val: {len(yva)}")
    print("tỉ lệ thật train:", " ".join(f"{c} {v:.3f}" for c, v in zip(CLASSES, np.bincount(ytr, minlength=N) / len(ytr))))
    rows = []
    folds = dtr.fold.to_numpy() if "fold" in dtr else np.zeros(len(ytr), int)
    for kind in ("none",) + VARIANTS:
        for k in range(N_FOLDS):                                           # CV theo fold trên train
            te = folds == k
            if not te.any() or (~te).sum() < 50:
                continue
            p = dict(W=[1.0] * N, b=[0.0] * N) if kind == "none" else fit(Ltr[~te], ytr[~te], kind, prior, a.reg)
            rows.append(dict(variant=kind, eval="trainCV", fold=k, **metrics(apply(Ltr[te], p), ytr[te])))
        p = dict(W=[1.0] * N, b=[0.0] * N) if kind == "none" else fit(Ltr, ytr, kind, prior, a.reg)
        rows.append(dict(variant=kind, eval="val", fold=-1, **metrics(apply(Lva, p), yva)))
    rep = pd.DataFrame(rows)
    d = OUT / "t68_calibrate"; d.mkdir(parents=True, exist_ok=True)
    rep.to_csv(d / f"{a.name}_report.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    cols = ["nll", "acc", "macro_f1", "ece"] + [f"pred_{c}" for c in CLASSES]
    s = rep.groupby(["eval", "variant"], sort=False)[cols].mean()
    print("\n== HIỆU CHỈNH (trainCV = trung bình 5 fold, fit trên 4 fold đo fold còn lại; val = fit toàn train, đo val)")
    print("   tỉ lệ thật val:", " ".join(f"{c} {v:.3f}" for c, v in zip(CLASSES, np.bincount(yva, minlength=N) / len(yva))))
    print(s.round(4).to_string())
    params = {kind: fit(Ltr, ytr, kind, prior, a.reg) for kind in VARIANTS}
    params["none"] = dict(W=[1.0] * N, b=[0.0] * N)
    print("\n== tham số (fit trên toàn train OOF): W, b theo lớp")
    for kind in VARIANTS:
        print(f"  {kind:6s} W " + " ".join(f"{c} {w:.2f}" for c, w in zip(CLASSES, params[kind]["W"])))
        print(f"  {'':6s} b " + " ".join(f"{c} {v:+.2f}" for c, v in zip(CLASSES, params[kind]["b"])))
    (WORK / "calib").mkdir(parents=True, exist_ok=True)
    out = WORK / "calib" / f"{a.name}.json"; out.write_text(json.dumps(params, indent=1))
    print("->", out, "|", d / f"{a.name}_report.csv")
