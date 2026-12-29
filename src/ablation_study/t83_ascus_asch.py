"""BỘ RIÊNG MỘT CẶP LỚP (mặc định ASCUS vs ASCH, --pair a b, mẫu dương = b): phân loại nhị phân, học yếu giám sát kiểu MIL. Chỉ dữ liệu RIVA (điểm GT train + val), UNI2-h ĐÓNG BĂNG, không LoRA (LoRA v5 đã thấy nhãn).
Dữ liệu: mỗi tế bào GT -> crop quanh tâm. "Yếu giám sát": nhãn chỉ gắn cho cả crop, không có mask / vị trí nhân -> ABMIL (Ilse et al. 2018, attention có cổng)
tự tìm patch token quan trọng trong 256 token của crop, thay vì dùng CLS của cả crop.
Hai góc nhìn: ctx = crop 224 px (1:1, nhân chỉ 2–3 patch) · zoom = crop 96 px phóng lên 224 (nhân khoảng 6–7 patch).
So 4 cấu hình: cls_linear / abmil x ctx / zoom.
Đánh giá: CV 5 fold THEO SLIDE trên train (AUC gộp, balanced acc tại ngưỡng 0, AUC trong từng slide) + val RIVA (trung bình 5 model fold).
Chạy:  python -u src/ablation_study/t83_ascus_asch.py dump
       python -u src/ablation_study/t83_ascus_asch.py eval
       thêm --pair ASCH HSIL --nk 2 --seeds 2 cho cặp nhiều mẫu (token chiếm chỗ: N x nk x 0.77 MB x 2 view)
Kết quả: <RIVA3_WORK>/t83/<a>_<b>/, <RIVA3_OUT>/t83_ascus_asch/<a>_<b>/{results.csv, oof_<cấu hình>.csv}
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, N_FOLDS, SEED, load_annotations, load_image, to_geom   # noqa: E402

D = WORK / "t83"; RES = OUT / "t83_ascus_asch"
VIEWS = {"ctx": 224, "zoom": 96}; NK = 4


def meta(pair):
    from t18_match_nodes import assign_folds, slide_of
    ann = load_annotations(); fold_of = assign_folds(ann)
    a = ann[ann.class_name.isin(pair)].reset_index(drop=True); xy = to_geom(a[["x", "y"]].to_numpy())
    return pd.DataFrame(dict(image_filename=a.image_filename, split=a.split, slide=a.image_filename.map(slide_of), fold=a.image_filename.map(fold_of).astype(int),
                             gx=xy[:, 0], gy=xy[:, 1], y=(a.class_name == pair[1]).astype(int), cls=a.class_name))


@torch.no_grad()
def dump(a, dev):
    from numpy.lib.format import open_memmap
    from features import load_backbone, MEAN, STD
    from geom import extract_patches, dihedral_tensor
    D.mkdir(parents=True, exist_ok=True); M = meta(a.pair); M.to_csv(D / "meta.csv", index=False)
    print(M.groupby(["split", "cls"]).size().to_string(), "\nslide:", M.groupby("cls").slide.nunique().to_dict(), flush=True)
    m = load_backbone(a.backbone, str(dev)); dt = next(m.parameters()).dtype; npt = m.num_prefix_tokens
    with torch.no_grad():
        t = m.forward_features(torch.zeros(1, 3, 224, 224, dtype=dt, device=dev))
    nt, dim = t.shape[1] - npt, t.shape[2]; N = len(M)
    for v, px in VIEWS.items():
        C = open_memmap(D / f"cls_{v}.npy", mode="w+", dtype=np.float16, shape=(N, NK, dim)); T = open_memmap(D / f"tok_{v}.npy", mode="w+", dtype=np.float16, shape=(N, NK, nt, dim))
        for f, idx in tqdm(M.groupby("image_filename", sort=False).indices.items(), desc=f"view {v}"):
            img = load_image(f); xy = M[["gx", "gy"]].to_numpy()[idx]
            p, _ = extract_patches(img, xy, px, fill=255.0)
            for k in range(NK):
                x = F.interpolate(dihedral_tensor(p, k) / 255.0, size=(224, 224), mode="bilinear", antialias=True, align_corners=False).to(dev)
                tk = m.forward_features(((x - MEAN.to(x)) / STD.to(x)).to(dt)).float().cpu().numpy().astype(np.float16)
                C[idx, k] = tk[:, 0]; T[idx, k] = tk[:, npt:]
        C.flush(); T.flush(); print(f"-> view {v}: {N} tế bào x {NK} hướng", flush=True)


class ABMIL(nn.Module):
    def __init__(self, dim, d=128, drop=0.25):
        super().__init__()
        self.enc = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, d), nn.GELU(), nn.Dropout(drop))
        self.V, self.U, self.w = nn.Linear(d, 64), nn.Linear(d, 64), nn.Linear(64, 1); self.clf = nn.Linear(d, 1)

    def forward(self, x):
        h = self.enc(x); a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1); a = torch.softmax(a, 1)
        return self.clf((a[..., None] * h).sum(1)).squeeze(-1)


def train_abmil(T, idx, y, a, dev, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = ABMIL(T.shape[-1]).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-2)
    pos = torch.tensor([(y == 0).sum() / max((y == 1).sum(), 1)], dtype=torch.float32, device=dev); m.train()
    for _ in range(a.epochs):
        for b in np.array_split(rng.permutation(len(idx)), max(1, len(idx) // a.bs)):
            k = rng.integers(NK, size=len(b)); x = torch.from_numpy(np.stack([np.asarray(T[idx[i], j]) for i, j in zip(b, k)]).astype(np.float32)).to(dev)
            loss = F.binary_cross_entropy_with_logits(m(x), torch.as_tensor(y[b], dtype=torch.float32, device=dev), pos_weight=pos)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return m.eval()


@torch.no_grad()
def score_abmil(m, T, idx, dev, bs=64):
    out = []
    for i in range(0, len(idx), bs):
        out.append(m(torch.from_numpy(np.asarray(T[idx[i:i + bs], 0]).astype(np.float32)).to(dev)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def fit_score(kind, Cl, T, tr, te_list, y, a, dev):
    if kind == "cls_linear":
        X = np.asarray(Cl[tr]).astype(np.float32).reshape(-1, Cl.shape[-1]); s = StandardScaler().fit(X)
        c = LogisticRegression(C=a.C, max_iter=3000, class_weight="balanced").fit(s.transform(X), np.repeat(y, NK))
        return [c.decision_function(s.transform(np.asarray(Cl[te, 0]).astype(np.float32))) for te in te_list]
    out = [np.zeros(len(te)) for te in te_list]
    for sd in range(a.seeds):
        m = train_abmil(T, tr, y, a, dev, SEED + sd)
        for j, te in enumerate(te_list):
            out[j] += score_abmil(m, T, te, dev)
    return [o / a.seeds for o in out]


def within_slide_auc(d):
    v, w = [], []
    for _, g in d.groupby("slide"):
        n1, n0 = int(g.y.sum()), int((1 - g.y).sum())
        if n1 >= 3 and n0 >= 3:
            v.append(roc_auc_score(g.y, g.s)); w.append(n1 * n0)
    return (float(np.average(v, weights=w)) if v else np.nan), len(v)


def evaluate(a, dev):
    M = pd.read_csv(D / "meta.csv"); RES.mkdir(parents=True, exist_ok=True); rows = []
    tr_all = np.flatnonzero(M.split == "train"); val = np.flatnonzero(M.split == "val"); y = M.y.to_numpy()
    print(f"cặp {a.pair[0]} / {a.pair[1]} (dương = {a.pair[1]}): train {len(tr_all)} ({int(y[tr_all].sum())} dương) | val {len(val)} ({int(y[val].sum())} dương)", flush=True)
    for v in VIEWS:
        Cl = np.load(D / f"cls_{v}.npy", mmap_mode="r"); T = np.load(D / f"tok_{v}.npy", mmap_mode="r")
        for kind in ("cls_linear", "abmil"):
            t0 = time.time(); oof = np.zeros(len(M)); sv = np.zeros(len(val)); nf = 0
            for g in sorted(M.fold[tr_all].unique()):
                tr = tr_all[M.fold.to_numpy()[tr_all] != g]; te = tr_all[M.fold.to_numpy()[tr_all] == g]
                if not len(te) or len(set(y[tr])) < 2:
                    continue
                s = fit_score(kind, Cl, T, tr, [te, val], y[tr], a, dev); oof[te] = s[0]; sv += s[1]; nf += 1
            sv /= max(nf, 1); dt = M.iloc[tr_all].assign(s=oof[tr_all]); ws, ns = within_slide_auc(dt)
            yt = y[tr_all]; pred = oof[tr_all] > 0
            r = dict(view=v, model=kind, cv_auc=roc_auc_score(yt, oof[tr_all]), cv_bal_acc=0.5 * (pred[yt == 1].mean() + (~pred[yt == 0]).mean()), cv_within_slide_auc=ws, n_slides_within=ns,
                     val_auc=roc_auc_score(y[val], sv) if len(set(y[val])) == 2 else np.nan, val_bal_acc=0.5 * ((sv[y[val] == 1] > 0).mean() + (sv[y[val] == 0] <= 0).mean()) if len(set(y[val])) == 2 else np.nan)
            rows.append(r); dt[["image_filename", "slide", "fold", "cls", "y", "s"]].to_csv(RES / f"oof_{v}_{kind}.csv", index=False, float_format="%.4f")
            print(f"=== {v} · {kind}: CV AUC {r['cv_auc']:.3f} BA {r['cv_bal_acc']:.3f} | trong slide {ws:.3f} ({ns} slide) | val AUC {r['val_auc']:.3f} BA {r['val_bal_acc']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    R = pd.DataFrame(rows); R.to_csv(RES / "results.csv", index=False, float_format="%.4f"); print("\n" + R.round(3).to_string(index=False), flush=True); print("->", RES, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dump", "eval"]); ap.add_argument("--backbone", default="uni2-h"); ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--C", type=float, default=0.01); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--pair", nargs=2, default=["ASCUS", "ASCH"]); ap.add_argument("--nk", type=int, default=4, help="số hướng lật / xoay lưu cho mỗi crop")
    a = ap.parse_args()
    NK = a.nk; tag = "_".join(a.pair); D = WORK / "t83" / tag; RES = OUT / "t83_ascus_asch" / tag
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    {"dump": dump, "eval": evaluate}[a.cmd](a, dev)
