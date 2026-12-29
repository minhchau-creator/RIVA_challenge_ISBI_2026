"""MODEL CHUYÊN cho ASCUS, ASCH + các nhãn hay bị nhầm với chúng: NILM, INFL, LSIL, HSIL (6 lớp). Học yếu giám sát: nhãn chỉ gắn cho cả crop, ABMIL tự tìm patch quan trọng. Chỉ dữ liệu RIVA.
UNI2-h ĐÓNG BĂNG, không LoRA. Lấy mọi ASCUS, ASCH; lớp đông giới hạn --cap tế bào train mỗi lớp (val giữ đủ).
3 cấu hình: ctx · cls_linear | zoom · cls_linear | zoom · abmil (zoom = crop 96 px phóng lên 224).
So với v5 trên CÙNG tế bào: tế bào GT có detection v5 đã ghép đúng lớp <= 15 px; điểm v5 = log p 6 lớp trong head 8 lớp (chuẩn hoá lại).
Báo: CV 5 fold THEO SLIDE và val RIVA (trung bình 5 model): AP + AUC một-chọi-còn-lại của ASCUS, ASCH, F1 argmax 6 lớp, macro-F1.
Chạy:  python -u src/ablation_study/t84_hard_group.py dump
       python -u src/ablation_study/t84_hard_group.py eval --oof MS_bg_oofall --base MS_bg
Kết quả: <RIVA3_WORK>/t84/, <RIVA3_OUT>/t84_hard_group/{results.csv, per_class.csv}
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
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, SEED, CLASSES, load_annotations, load_image, to_geom   # noqa: E402

D = WORK / "t84"; RES = OUT / "t84_hard_group"
CL = ["NILM", "INFL", "ASCUS", "LSIL", "ASCH", "HSIL"]; NC = len(CL)
VIEWS = {"ctx": 224, "zoom": 96}; TOK_VIEW = "zoom"


def meta(cap):
    from t18_match_nodes import assign_folds, slide_of
    ann = load_annotations(); fold_of = assign_folds(ann); a = ann[ann.class_name.isin(CL)].reset_index(drop=True); xy = to_geom(a[["x", "y"]].to_numpy())
    m = pd.DataFrame(dict(image_filename=a.image_filename, split=a.split, slide=a.image_filename.map(slide_of), fold=a.image_filename.map(fold_of).astype(int), gx=xy[:, 0], gy=xy[:, 1], cls=a.class_name, y=a.class_name.map(CL.index).astype(int)))
    tr = m[m.split == "train"]; keep = pd.concat([g.sample(min(len(g), cap), random_state=SEED) for _, g in tr.groupby("cls")])
    return pd.concat([keep, m[m.split == "val"]]).sort_values(["split", "image_filename"]).reset_index(drop=True)


@torch.no_grad()
def dump(a, dev):
    from numpy.lib.format import open_memmap
    from features import load_backbone, MEAN, STD
    from geom import extract_patches, dihedral_tensor
    D.mkdir(parents=True, exist_ok=True); M = meta(a.cap); M.to_csv(D / "meta.csv", index=False)
    print(M.groupby(["split", "cls"]).size().unstack(0).reindex(CL).to_string(), flush=True)
    m = load_backbone(a.backbone, str(dev)); dt = next(m.parameters()).dtype; npt = m.num_prefix_tokens
    t = m.forward_features(torch.zeros(1, 3, 224, 224, dtype=dt, device=dev)); nt, dim = t.shape[1] - npt, t.shape[2]; N = len(M)
    for v, px in VIEWS.items():
        C = open_memmap(D / f"cls_{v}.npy", mode="w+", dtype=np.float16, shape=(N, a.nk, dim))
        T = open_memmap(D / f"tok_{v}.npy", mode="w+", dtype=np.float16, shape=(N, a.nk, nt, dim)) if v == TOK_VIEW else None
        for f, idx in tqdm(M.groupby("image_filename", sort=False).indices.items(), desc=f"view {v}", mininterval=20):
            img = load_image(f); p, _ = extract_patches(img, M[["gx", "gy"]].to_numpy()[idx], px, fill=255.0)
            for k in range(a.nk):
                x = F.interpolate(dihedral_tensor(p, k) / 255.0, size=(224, 224), mode="bilinear", antialias=True, align_corners=False).to(dev)
                tk = m.forward_features(((x - MEAN.to(x)) / STD.to(x)).to(dt)).float().cpu().numpy().astype(np.float16)
                C[idx, k] = tk[:, 0]
                if T is not None:
                    T[idx, k] = tk[:, npt:]
        C.flush(); print(f"-> view {v}: {N} tế bào x {a.nk} hướng" + (" (+ token)" if T is not None else ""), flush=True)
        if T is not None:
            T.flush()


class ABMIL(nn.Module):
    def __init__(self, dim, d=128, drop=0.25):
        super().__init__()
        self.enc = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, d), nn.GELU(), nn.Dropout(drop))
        self.V, self.U, self.w = nn.Linear(d, 64), nn.Linear(d, 64), nn.Linear(64, 1); self.clf = nn.Linear(d, NC)

    def forward(self, x):
        h = self.enc(x); a = torch.softmax(self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1), 1)
        return self.clf((a[..., None] * h).sum(1))


def class_w(y, dev):
    c = np.bincount(y, minlength=NC).astype(float); w = c.sum() / np.maximum(c, 1); return torch.as_tensor(w / w.mean(), dtype=torch.float32, device=dev)


def train_abmil(T, idx, y, a, dev, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); m = ABMIL(T.shape[-1]).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-2); cw = class_w(y, dev); m.train()
    for _ in range(a.epochs):
        for b in np.array_split(rng.permutation(len(idx)), max(1, len(idx) // a.bs)):
            k = rng.integers(T.shape[1], size=len(b)); x = torch.from_numpy(np.stack([np.asarray(T[idx[i], j]) for i, j in zip(b, k)]).astype(np.float32)).to(dev)
            loss = F.cross_entropy(m(x), torch.as_tensor(y[b], dtype=torch.long, device=dev), weight=cw); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return m.eval()


@torch.no_grad()
def score_abmil(m, T, idx, dev, bs=64):
    return np.concatenate([torch.log_softmax(m(torch.from_numpy(np.asarray(T[idx[i:i + bs], 0]).astype(np.float32)).to(dev)), 1).cpu().numpy() for i in range(0, len(idx), bs)]) if len(idx) else np.zeros((0, NC))


def fit_score(kind, X, tr, te_list, y, a, dev):
    if kind == "cls_linear":
        A = np.asarray(X[tr]).astype(np.float32).reshape(-1, X.shape[-1]); s = StandardScaler().fit(A); p = PCA(min(256, A.shape[1], len(A) - 1), random_state=0).fit(s.transform(A))
        c = LogisticRegression(C=a.C, max_iter=2000, class_weight="balanced").fit(p.transform(s.transform(A)), np.repeat(y, X.shape[1])); order = np.argsort(c.classes_)
        return [c.predict_log_proba(p.transform(s.transform(np.asarray(X[te, 0]).astype(np.float32))))[:, order] for te in te_list]
    out = [np.zeros((len(te), NC)) for te in te_list]
    for sd in range(a.seeds):
        m = train_abmil(X, tr, y, a, dev, SEED + sd)
        for j, te in enumerate(te_list):
            out[j] += score_abmil(m, X, te, dev)
    return [o / a.seeds for o in out]


def v5_scores(M, oof, base):
    """Điểm v5 trên chính các tế bào: detection đã ghép đúng lớp GT, gần nhất <= 15 px. Trả (N, 6) log p + mask có ghép."""
    from t76_gnn_context import load_pred, norm_logp
    S, has = np.full((len(M), NC), np.nan), np.zeros(len(M), bool); ids = [CLASSES.index(c) for c in CL]
    for sp, name in (("train", oof), ("val", base)):
        d = load_pred(name, [sp]); d = d[d.y_label >= 0].reset_index(drop=True); L = norm_logp(d)[:, ids]; by = d.groupby("image_filename").indices; cls = np.array(CLASSES)
        for f, idx in M[M.split == sp].groupby("image_filename", sort=False).indices.items():
            ii = M[(M.split == sp) & (M.image_filename == f)].index.to_numpy()
            if f not in by:
                continue
            q = by[f]; dist, j = cKDTree(d[["x", "y"]].to_numpy()[q]).query(M[["gx", "gy"]].to_numpy()[ii])
            ok = (dist <= 15) & (cls[d.y_label.to_numpy()[q[j]].astype(int)] == M.cls.to_numpy()[ii])
            S[ii[ok]] = L[q[j[ok]]]; has[ii[ok]] = True
    return S, has


def report(name, split, y, S):
    pred = S.argmax(1); f = f1_score(y, pred, labels=range(NC), average=None, zero_division=0); r = dict(model=name, set=split, n=len(y), macro_f1=f.mean(), acc=(pred == y).mean())
    P = np.exp(S - S.max(1, keepdims=True)); P = P / P.sum(1, keepdims=True); per = []
    for i, c in enumerate(CL):
        yy = y == i
        if yy.any() and (~yy).any():
            per.append(dict(model=name, set=split, cls=c, n=int(yy.sum()), prevalence=yy.mean(), AP=AP(yy, P[:, i]), AUC=roc_auc_score(yy, P[:, i]), F1=f[i], pred_n=int((pred == i).sum())))
    for x in per:
        if x["cls"] in ("ASCUS", "ASCH"):
            r.update({f"AP_{x['cls']}": x["AP"], f"AUC_{x['cls']}": x["AUC"], f"F1_{x['cls']}": x["F1"]})
    return r, per


def evaluate(a, dev):
    M = pd.read_csv(D / "meta.csv"); RES.mkdir(parents=True, exist_ok=True); y = M.y.to_numpy(); tr_all = np.flatnonzero(M.split == "train"); val = np.flatnonzero(M.split == "val")
    Sv5, has = v5_scores(M, a.oof, a.base); print(f"train {len(tr_all)} | val {len(val)} | có điểm v5 trên cùng tế bào: train {has[tr_all].mean():.1%}, val {has[val].mean():.1%}", flush=True)
    rows, per = [], []
    cvm = np.intersect1d(tr_all, np.flatnonzero(has)); vm = np.intersect1d(val, np.flatnonzero(has))
    for sp, ii in (("CV", cvm), ("val", vm)):
        r, p = report("v5", sp, y[ii], Sv5[ii]); rows.append(r); per += p
    for v, kind, X in [("ctx", "cls_linear", "cls"), ("zoom", "cls_linear", "cls"), ("zoom", "abmil", "tok")]:
        t0 = time.time(); Z = np.load(D / f"{X}_{v}.npy", mmap_mode="r"); O = np.zeros((len(M), NC)); Sv = np.zeros((len(val), NC)); nf = 0
        for g in sorted(M.fold[tr_all].unique()):
            tr, te = tr_all[M.fold.to_numpy()[tr_all] != g], tr_all[M.fold.to_numpy()[tr_all] == g]
            s = fit_score(kind, Z, tr, [te, val], y[tr], a, dev); O[te] = s[0]; Sv += s[1]; nf += 1
        Sv /= max(nf, 1); pos = pd.Series(np.arange(len(val)), index=val)[vm].to_numpy(); name = f"{v} · {kind}"
        for sp, ii, S in (("CV", cvm, O[cvm]), ("val", vm, Sv[pos])):
            r, p = report(name, sp, y[ii], S); rows.append(r); per += p
            print(f"=== {name} [{sp}] macro-F1 {r['macro_f1']:.3f} | ASCUS AP {r.get('AP_ASCUS', np.nan):.3f} F1 {r.get('F1_ASCUS', np.nan):.3f} | ASCH AP {r.get('AP_ASCH', np.nan):.3f} F1 {r.get('F1_ASCH', np.nan):.3f} ({time.time() - t0:.0f}s)", flush=True)
    R = pd.DataFrame(rows); P = pd.DataFrame(per); R.to_csv(RES / "results.csv", index=False, float_format="%.4f"); P.to_csv(RES / "per_class.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 220); print("\n" + R.round(3).to_string(index=False)); print("\nTheo lớp (val):\n" + P[P.set == "val"].round(3).to_string(index=False)); print("->", RES, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dump", "eval"]); ap.add_argument("--backbone", default="uni2-h"); ap.add_argument("--device", default="cuda")
    ap.add_argument("--cap", type=int, default=1000); ap.add_argument("--nk", type=int, default=2); ap.add_argument("--oof", default="MS_bg_oofall"); ap.add_argument("--base", default="MS_bg")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--C", type=float, default=0.01); ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    {"dump": dump, "eval": evaluate}[a.cmd](a, dev)
