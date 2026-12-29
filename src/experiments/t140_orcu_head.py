"""T140 · Thử NHANH loss ORCU (orcu_loss.py) trên CPU, KHÔNG train lại v5: head MLP nhỏ trên embedding z (UNI2-h + LoRA của v5) đã dump bởi t76.
So 4 loss cùng kiến trúc / dữ liệu / trọng số lớp / số epoch:
  ce    : CE 9 lớp (8 Bethesda + nền) — mốc
  nbr   : CE với nhãn mềm theo lớp lân cận (eps 0.2, như v5 --nbr_eps)
  sord  : chỉ SoftCE (SORD trên thang NILM<ASCUS<LSIL<ASCH<HSIL<SCC) — ablation: phần LBE có giúp không
  orcu  : SoftCE + LBE (s = 3.0, như bài)
Dữ liệu: <WORK>/t76/<save>/ keepers.csv (Y: 0..7 lớp, 8 = nền; fold; split), z_train.npy (OOF), z_eval_f{f}.npy (val / test theo encoder fold f).
CV: 5 fold theo slide (cột fold) trên train -> OOF; val: model fold f áp lên z_eval_f{f}, trung bình xác suất 5 fold (giống t90).
Đo trên nút CÓ NHÃN: macro-F1 8 lớp, acc, MAE hạng trên thang, tỉ lệ lỗi xa (|Δhạng| ≥ 2), QWK trên thang, ECE (15 bin, xác suất 8 lớp có điều kiện),
  tỉ lệ một đỉnh, F1 từng lớp; + AUC nền-vs-tế bào. Trung bình ± độ lệch qua --seeds.
Chạy:  python -u src/experiments/t140_orcu_head.py --save ms_bgC
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage2"))
from config import WORK, CLASSES   # noqa: E402
from orcu_loss import orcu_loss, unimodal_rate, chain_rank, CHAIN   # noqa: E402

NC = len(CLASSES); BG = NC; NOUT = NC + 1
NBR = {"ASCUS": ["NILM", "LSIL"], "ASCH": ["HSIL", "NILM"], "HSIL": ["ASCH", "SCC"], "SCC": ["HSIL"], "LSIL": ["ASCUS"]}   # = t62_mslora.NBR


def nbr_matrix(eps):
    S = torch.eye(NOUT)
    for c, nb in NBR.items():
        i = CLASSES.index(c); S[i, i] = 1 - eps; S[i, [CLASSES.index(n) for n in nb]] = eps / len(nb)
    return S


def class_weights(y, power=0.5):
    cnt = np.bincount(y, minlength=NOUT).astype(np.float64) + 1; w = (cnt / cnt.mean()) ** (-power)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


class Head(nn.Module):
    def __init__(self, d, h, p):
        super().__init__(); self.net = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, NOUT))

    def forward(self, x):
        return self.net(x)


def loss_of(kind, out, y, w, a, S):
    if kind == "orcu":
        return orcu_loss(out, y, weight=w, s=a.s, lbe_w=a.lbe_w)[0]
    if kind == "sord":
        return orcu_loss(out, y, weight=w, soft_only=True)[0]
    T = S[y] if kind == "nbr" else F.one_hot(y, NOUT).float()
    return (w * -(T * F.log_softmax(out.float(), 1)).sum(1)).sum() / w.sum()


def fit(kind, X, y, a, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m = Head(X.shape[1], a.hidden, a.dropout); opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd)
    cw = class_weights(y.numpy()); S = nbr_matrix(a.nbr_eps); n = len(y); steps = a.epochs * ((n + a.bs - 1) // a.bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    m.train()
    for _ in range(a.epochs):
        for i in torch.randperm(n).split(a.bs):
            loss = loss_of(kind, m(X[i]), y[i], cw[y[i]], a, S); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return m.eval()


@torch.no_grad()
def predict(m, X):
    return torch.cat([torch.softmax(m(X[i:i + 8192]), 1) for i in range(0, len(X), 8192)])


def qwk(t, p, K):
    O = np.zeros((K, K)); np.add.at(O, (t, p), 1)
    E = np.outer(O.sum(1), O.sum(0)) / max(O.sum(), 1); Wt = (np.arange(K)[:, None] - np.arange(K)[None]) ** 2 / (K - 1) ** 2
    return 1 - (Wt * O).sum() / max((Wt * E).sum(), 1e-9)


def ece(conf, correct, nb=15):
    e, edges = 0.0, np.linspace(0, 1, nb + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return e


def metrics(P, Y):
    """P (N, 9) xác suất; Y (N,) nhãn 0..8. Chỉ số trên nút có nhãn (Y < BG) + AUC nền."""
    from sklearn.metrics import f1_score, roc_auc_score
    lab = Y < BG; p8 = P[lab, :NC] / P[lab, :NC].sum(1, keepdims=True); y8 = Y[lab]; pr = p8.argmax(1)
    rk = chain_rank(NOUT).numpy(); tr, prr = rk[y8], rk[pr]; both = (tr >= 0) & (prr >= 0); dr = np.abs(tr[both] - prr[both])
    f1c = f1_score(y8, pr, labels=range(NC), average=None, zero_division=0)
    out = dict(macroF1=f1c.mean(), acc=(pr == y8).mean(), MAE_hang=dr.mean(), loi_xa=(dr >= 2).mean(),
               QWK_thang=qwk(tr[both], prr[both], len(CHAIN)), ECE=ece(p8.max(1), (pr == y8).astype(float)),
               mot_dinh=unimodal_rate(torch.tensor(P[lab]), torch.tensor(y8)), AUC_nen=roc_auc_score(lab, 1 - P[:, BG]))
    out.update({f"F1_{c}": f for c, f in zip(CLASSES, f1c)})
    return out


def main(a):
    torch.set_num_threads(a.threads); t0 = time.time()
    D = WORK / "t76" / a.save
    if not (D / "keepers.csv").exists():
        avail = sorted(p.name for p in (WORK / "t76").glob("*") if (p / "z_train.npy").exists()) if (WORK / "t76").exists() else []
        sys.exit(f"!! không thấy {D}/keepers.csv. Các bản t76 có z: {avail}")
    K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum()); Kt, Ke = K.iloc[:nt], K.iloc[nt:]
    Zt = np.load(D / "z_train.npy", mmap_mode="r").astype(np.float32); mu, sd = Zt.mean(0), Zt.std(0) + 1e-6
    Xt = torch.from_numpy((Zt - mu) / sd); Yt = torch.from_numpy(Kt.Y.to_numpy().astype(np.int64)); ft = Kt.fold.to_numpy()
    Ye = Ke.Y.to_numpy().astype(np.int64); val = (Ke.split == "val").to_numpy()
    folds = sorted(set(ft[ft >= 0]))
    print(f"[t140] {a.save}: train {nt} nút ({(Yt < BG).float().mean():.1%} có nhãn), eval {len(Ke)} nút (val có nhãn {(Ye[val] < BG).sum()}) | "
          f"z {Xt.shape[1]} chiều | fold {folds} | loss {a.losses} | seed {a.seeds}", flush=True)
    Ze = {f: torch.from_numpy((np.load(D / f"z_eval_f{f}.npy", mmap_mode="r").astype(np.float32) - mu) / sd) for f in folds}
    rows = []
    for kind in a.losses:
        for seed in range(a.seeds):
            oof = np.zeros((nt, NOUT), np.float32); pe = np.zeros((len(Ke), NOUT), np.float32)
            for f in folds:
                tr = ft != f; m = fit(kind, Xt[tr], Yt[tr], a, seed * 100 + f)
                oof[ft == f] = predict(m, Xt[ft == f]).numpy(); pe += predict(m, Ze[f]).numpy() / len(folds)
            for split, P, Y in (("train_oof", oof[ft >= 0], Yt.numpy()[ft >= 0]), ("val", pe[val], Ye[val])):
                r = dict(loss=kind, seed=seed, split=split, **metrics(P, Y)); rows.append(r)
                print(f"  {kind:5s} seed {seed} {split:9s} | F1 {r['macroF1']:.4f} acc {r['acc']:.4f} MAE {r['MAE_hang']:.3f} xa {r['loi_xa']:.3f} "
                      f"QWK {r['QWK_thang']:.3f} ECE {r['ECE']:.4f} 1đỉnh {r['mot_dinh']:.3f} AUCnền {r['AUC_nen']:.4f}   ({(time.time() - t0) / 60:.1f} phút)", flush=True)
            if a.write and seed == 0:
                np.save(D / f"t140_{kind}_val_prob.npy", pe)
    R = pd.DataFrame(rows); R.to_csv(D / "t140_orcu_head.csv", index=False)
    cols = ["macroF1", "acc", "MAE_hang", "loi_xa", "QWK_thang", "ECE", "mot_dinh", "AUC_nen"] + [f"F1_{c}" for c in CLASSES]
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    for split in ("train_oof", "val"):
        g = R[R.split == split].groupby("loss", sort=False)[cols]
        print(f"\n=== {split}: trung bình (± độ lệch) qua {a.seeds} seed", flush=True)
        print(g.mean().round(4).to_string(), flush=True)
        if a.seeds > 1:
            print(g.std().round(4).add_prefix("sd_")[["sd_macroF1", "sd_MAE_hang", "sd_ECE"]].to_string(), flush=True)
    print("\nĐọc: ORCU có ích nếu (so với ce VÀ nbr) MAE_hang / loi_xa / ECE giảm, QWK / mot_dinh tăng mà macroF1 không giảm quá độ lệch seed.\n"
          f"-> {D / 't140_orcu_head.csv'}\n=== DONE t140 ({(time.time() - t0) / 60:.1f} phút)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default="ms_bgC", help="thư mục <WORK>/t76/<save> (đã chạy t76 dump)")
    ap.add_argument("--losses", nargs="+", default=["ce", "nbr", "sord", "orcu"], choices=["ce", "nbr", "sord", "orcu"])
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--hidden", type=int, default=512); ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--s", type=float, default=3.0, help="barrier scale của ORCU (bài: 3.0 cho ảnh)")
    ap.add_argument("--lbe_w", type=float, default=1.0, help="trọng số L_LBE (bài: 1)")
    ap.add_argument("--nbr_eps", type=float, default=0.2)
    ap.add_argument("--threads", type=int, default=8, help="số luồng CPU (máy dùng chung)")
    ap.add_argument("--write", action="store_true", help="lưu xác suất val (seed 0) mỗi loss -> t140_<loss>_val_prob.npy")
    main(ap.parse_args())
