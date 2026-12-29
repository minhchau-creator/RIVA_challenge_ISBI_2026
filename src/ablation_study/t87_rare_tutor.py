"""GIA SƯ LỚP HIẾM: mỗi lớp hiếm một model nhị phân, chỉ so với các lớp hay nhầm với nó. Học yếu giám sát (nhãn gắn cho cả crop, ABMIL tự tìm patch). Chỉ dữ liệu RIVA, UNI2-h ĐÓNG BĂNG, không LoRA.
  ASCUS vs {NILM, INFL, LSIL}    ·    ASCH vs {HSIL, INFL, LSIL, SCC}
View zoom = crop 96 px phóng lên 224 (nhân khoảng 6–7 patch). 3 cấu hình: cls_linear | abmil (âm ngẫu nhiên) | abmil_hard (âm khó: ưu tiên ô mà v5 OOF cho điểm lớp hiếm cao).
Mỗi epoch: mọi mẫu dương + --neg_ratio x số dương mẫu âm, lấy lại từ đầu. v5 chỉ dùng để chọn âm ở fold train (OOF) và làm mốc.
So với v5 trên CÙNG tế bào (có detection v5 đúng lớp <= 15 px); điểm v5 = log p(hiếm) − log tổng p(các lớp gần). Thêm 'fusion' = hồi quy logistic trên (điểm v5, điểm gia sư), học bằng CV theo slide -> ước lượng phần gia sư có thể thêm khi ghép vào kiến trúc chính.
'v5 cận LSIL / HSIL' = thang điểm không cần train: tế bào có p(LSIL hoặc HSIL) của v5 càng gần 50 % thì càng nghi ASCUS / ASCH.
CV 5 fold THEO SLIDE + val RIVA (trung bình 5 model). AP tính với tỉ lệ dương thật của tập dump (train cap ngẫu nhiên, val đủ). AUC theo từng lớp gần.
ĐIỀU KIỆN để tích hợp: AP tăng >= 0.02 ở cả CV và val.
Chạy:  python -u src/ablation_study/t87_rare_tutor.py dump
       python -u src/ablation_study/t87_rare_tutor.py eval
Kết quả: <RIVA3_WORK>/t87/, <RIVA3_OUT>/t87_rare_tutor/{results.csv, scores_<lớp>_<cấu hình>.csv}. scores_*.csv = điểm OOF train + val, dùng làm nhãn mềm khi tích hợp.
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
from sklearn.metrics import average_precision_score as AP, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, SEED, CLASSES, load_annotations, load_image, to_geom   # noqa: E402

D = WORK / "t87"; RES = OUT / "t87_rare_tutor"; PX = 96
TASKS = {"ASCUS": ["NILM", "INFL", "LSIL"], "ASCH": ["HSIL", "INFL", "LSIL", "SCC"]}
ANCHOR = {"ASCUS": "LSIL", "ASCH": "HSIL"}                                    # lớp mà nhãn 'chưa đủ tiêu chuẩn' đang nghi ngờ
CL = sorted({c for k, v in TASKS.items() for c in [k] + v})


def meta(cap):
    from t18_match_nodes import assign_folds, slide_of
    ann = load_annotations(); fold_of = assign_folds(ann); a = ann[ann.class_name.isin(CL)].reset_index(drop=True); xy = to_geom(a[["x", "y"]].to_numpy())
    m = pd.DataFrame(dict(image_filename=a.image_filename, split=a.split, slide=a.image_filename.map(slide_of), fold=a.image_filename.map(fold_of).astype(int), gx=xy[:, 0], gy=xy[:, 1], cls=a.class_name))
    tr = m[m.split == "train"]; keep = pd.concat([g.sample(min(len(g), cap), random_state=SEED) for _, g in tr.groupby("cls")])
    return pd.concat([keep, m[m.split == "val"]]).sort_values(["split", "image_filename"]).reset_index(drop=True)


@torch.no_grad()
def dump(a, dev):
    from numpy.lib.format import open_memmap
    from features import load_backbone, MEAN, STD
    from geom import extract_patches, dihedral_tensor
    D.mkdir(parents=True, exist_ok=True); M = meta(a.cap); M.to_csv(D / "meta.csv", index=False)
    print(M.groupby(["split", "cls"]).size().unstack(0).to_string(), flush=True)
    m = load_backbone(a.backbone, str(dev)); dt = next(m.parameters()).dtype; npt = m.num_prefix_tokens
    t = m.forward_features(torch.zeros(1, 3, 224, 224, dtype=dt, device=dev)); nt, dim = t.shape[1] - npt, t.shape[2]; N = len(M)
    C = open_memmap(D / "cls.npy", mode="w+", dtype=np.float16, shape=(N, a.nk, dim)); T = open_memmap(D / "tok.npy", mode="w+", dtype=np.float16, shape=(N, a.nk, nt, dim))
    for f, idx in tqdm(M.groupby("image_filename", sort=False).indices.items(), desc="dump zoom", mininterval=20):
        img = load_image(f); p, _ = extract_patches(img, M[["gx", "gy"]].to_numpy()[idx], PX, fill=255.0)
        for k in range(a.nk):
            x = F.interpolate(dihedral_tensor(p, k) / 255.0, size=(224, 224), mode="bilinear", antialias=True, align_corners=False).to(dev)
            tk = m.forward_features(((x - MEAN.to(x)) / STD.to(x)).to(dt)).float().cpu().numpy().astype(np.float16); C[idx, k] = tk[:, 0]; T[idx, k] = tk[:, npt:]
    C.flush(); T.flush(); print(f"-> dump xong: {N} tế bào x {a.nk} hướng", flush=True)


class ABMIL(nn.Module):
    def __init__(self, dim, d=128, drop=0.25):
        super().__init__()
        self.enc = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, d), nn.GELU(), nn.Dropout(drop))
        self.V, self.U, self.w = nn.Linear(d, 64), nn.Linear(d, 64), nn.Linear(64, 1); self.clf = nn.Linear(d, 1)

    def forward(self, x):
        h = self.enc(x); a = torch.softmax(self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1), 1)
        return self.clf((a[..., None] * h).sum(1)).squeeze(-1)


def batch_tok(T, idx, k=None, rng=None):
    k = np.zeros(len(idx), int) if rng is None else rng.integers(T.shape[1], size=len(idx))
    return torch.from_numpy(np.stack([np.asarray(T[i, j]) for i, j in zip(idx, k)]).astype(np.float32))


def train_abmil(T, tr, y, hard, a, dev, seed):
    """tr: chỉ số train; y 0/1; hard: điểm v5 OOF chuẩn rank [0, 1] của từng phần tử tr (None = âm ngẫu nhiên)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed); m = ABMIL(T.shape[-1]).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-2)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0); n_neg = min(len(neg), int(a.neg_ratio * len(pos))); pw = torch.tensor([n_neg / max(len(pos), 1)], dtype=torch.float32, device=dev)
    p = None if hard is None else (1 + a.hard_w * hard[neg] ** 2) / (1 + a.hard_w * hard[neg] ** 2).sum(); m.train()
    for _ in range(a.epochs):
        ep = rng.permutation(np.r_[pos, rng.choice(neg, n_neg, replace=False, p=p)])
        for b in np.array_split(ep, max(1, len(ep) // a.bs)):
            x = batch_tok(T, tr[b], rng=rng).to(dev); loss = F.binary_cross_entropy_with_logits(m(x), torch.as_tensor(y[b], dtype=torch.float32, device=dev), pos_weight=pw); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return m.eval()


@torch.no_grad()
def score_abmil(m, T, idx, dev, bs=64):
    return np.concatenate([m(batch_tok(T, idx[i:i + bs]).to(dev)).cpu().numpy() for i in range(0, len(idx), bs)]) if len(idx) else np.zeros(0)


def fit_score(kind, Cl, T, tr, te_list, y, hard, a, dev):
    if kind == "cls_linear":
        A = np.asarray(Cl[tr]).astype(np.float32).reshape(-1, Cl.shape[-1]); s = StandardScaler().fit(A); p = PCA(min(256, A.shape[1], len(A) - 1), random_state=0).fit(s.transform(A))
        c = LogisticRegression(C=a.C, max_iter=2000, class_weight="balanced").fit(p.transform(s.transform(A)), np.repeat(y, Cl.shape[1]))
        return [c.decision_function(p.transform(s.transform(np.asarray(Cl[te, 0]).astype(np.float32)))) for te in te_list]
    out = [np.zeros(len(te)) for te in te_list]
    for sd in range(a.seeds):
        m = train_abmil(T, tr, y, hard if kind == "abmil_hard" else None, a, dev, SEED + sd)
        for j, te in enumerate(te_list):
            out[j] += score_abmil(m, T, te, dev)
    return [o / a.seeds for o in out]


def v5_all(M, oof, base):
    """Log p 8 lớp của v5 cho tế bào GT: detection đúng lớp, gần nhất <= 15 px. Trả (N, 8) + mask."""
    from t76_gnn_context import load_pred, norm_logp
    S, has = np.full((len(M), len(CLASSES)), np.nan), np.zeros(len(M), bool); cls = np.array(CLASSES)
    for sp, name in (("train", oof), ("val", base)):
        d = load_pred(name, [sp]); d = d[d.y_label >= 0].reset_index(drop=True); L = norm_logp(d); by = d.groupby("image_filename").indices; Ms = M[M.split == sp]
        for f, ii in Ms.groupby("image_filename", sort=False).indices.items():
            ii = Ms.index.to_numpy()[ii]
            if f not in by:
                continue
            q = by[f]; dist, j = cKDTree(d[["x", "y"]].to_numpy()[q]).query(M[["gx", "gy"]].to_numpy()[ii]); ok = (dist <= 15) & (cls[d.y_label.to_numpy()[q[j]].astype(int)] == M.cls.to_numpy()[ii])
            S[ii[ok]] = L[q[j[ok]]]; has[ii[ok]] = True
    return S, has


def v5_task(S, target, near):
    t, n = CLASSES.index(target), [CLASSES.index(c) for c in near]
    return S[:, t] - np.logaddexp.reduce(S[:, n], axis=1)


def v5_borderline(S, anchor):
    """Thang điểm 'chưa đủ tiêu chuẩn': p(anchor) càng gần 50 % thì điểm càng cao (LSIL 45 % / không LSIL 55 % -> gần ranh giới)."""
    p = np.clip(np.exp(S[:, CLASSES.index(anchor)]), 1e-6, 1 - 1e-6)
    return -np.abs(np.log(p) - np.log1p(-p))


def metrics(name, sp, target, near, cls, s):
    y = cls == target; r = dict(target=target, model=name, set=sp, n=len(y), n_pos=int(y.sum()), prevalence=y.mean(), AP=AP(y, s), AUC=roc_auc_score(y, s))
    for c in near:
        m = y | (cls == c)
        if (cls == c).sum() >= 5:
            r[f"AUC_vs_{c}"] = roc_auc_score(y[m], s[m])
    return r


def fusion(s_v, s_t, y, folds, s_v2, s_t2):
    """CV theo fold trên train -> điểm fusion OOF; model học trên toàn train -> điểm val."""
    def scale(a, ref):
        return (a - ref.mean()) / (ref.std() + 1e-6)
    X = np.c_[scale(s_v, s_v), scale(s_t, s_t)]; o = np.zeros(len(y))
    for g in np.unique(folds):
        o[folds == g] = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(X[folds != g], y[folds != g]).decision_function(X[folds == g])
    return o, LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(X, y).decision_function(np.c_[scale(s_v2, s_v), scale(s_t2, s_t)])


def evaluate(a, dev):
    M = pd.read_csv(D / "meta.csv"); RES.mkdir(parents=True, exist_ok=True); Sv5, has = v5_all(M, a.oof, a.base); Cl = np.load(D / "cls.npy", mmap_mode="r"); T = np.load(D / "tok.npy", mmap_mode="r"); rows = []
    print(f"có điểm v5 trên cùng tế bào: train {has[M.split == 'train'].mean():.1%}, val {has[M.split == 'val'].mean():.1%}", flush=True)
    fold, cls, split = M.fold.to_numpy(), M.cls.to_numpy(), M.split.to_numpy()
    for target, near in TASKS.items():
        sel = np.flatnonzero(np.isin(cls, [target] + near)); tr_all, val = sel[split[sel] == "train"], sel[split[sel] == "val"]; y = (cls == target).astype(int); v = v5_task(Sv5, target, near)
        cv_m, val_m = tr_all[has[tr_all]], val[has[val]]; print(f"\n##### {target} vs {near}: train {len(tr_all)} ({int(y[tr_all].sum())} dương) | val {len(val)} ({int(y[val].sum())} dương)", flush=True)
        bl = v5_borderline(Sv5, ANCHOR[target])
        for sp, ii in (("CV", cv_m), ("val", val_m)):
            rows.append(metrics("v5", sp, target, near, cls[ii], v[ii])); rows.append(metrics(f"v5 cận {ANCHOR[target]}", sp, target, near, cls[ii], bl[ii]))
        for kind in ("cls_linear", "abmil", "abmil_hard"):
            t0 = time.time(); O = np.zeros(len(M)); Sv = np.zeros(len(val))
            for g in sorted(np.unique(fold[tr_all])):
                tr, te = tr_all[fold[tr_all] != g], tr_all[fold[tr_all] == g]; h = None
                if kind == "abmil_hard":
                    u = v[tr]; u = np.where(np.isnan(u), np.nanmedian(u), u); h = pd.Series(u).rank(pct=True).to_numpy()
                s = fit_score(kind, Cl, T, tr, [te, val], y[tr], h, a, dev); O[te] = s[0]; Sv += s[1]
            Sv /= len(np.unique(fold[tr_all])); O2 = O.copy(); O2[val] = Sv
            for sp, ii in (("CV", cv_m), ("val", val_m)):
                rows.append(metrics(kind, sp, target, near, cls[ii], O2[ii]))
            fo, fv = fusion(v[cv_m], O2[cv_m], y[cv_m], fold[cv_m], v[val_m], O2[val_m])
            rows.append(metrics(f"{kind}+v5", "CV", target, near, cls[cv_m], fo)); rows.append(metrics(f"{kind}+v5", "val", target, near, cls[val_m], fv))
            pd.DataFrame(dict(image_filename=M.image_filename.to_numpy()[sel], gx=M.gx.to_numpy()[sel], gy=M.gy.to_numpy()[sel], split=split[sel], cls=cls[sel], score=O2[sel])).to_csv(RES / f"scores_{target}_{kind}.csv", index=False, float_format="%.4f")
            R = pd.DataFrame(rows); B = R[(R.target == target)]; g = lambda m, sp: float(B[(B.model == m) & (B.set == sp)].AP.iloc[0])
            print(f"=== {target} · {kind}: AP CV {g(kind, 'CV'):.3f} (v5 {g('v5', 'CV'):.3f}, fusion {g(kind + '+v5', 'CV'):.3f}) | AP val {g(kind, 'val'):.3f} (v5 {g('v5', 'val'):.3f}, fusion {g(kind + '+v5', 'val'):.3f}) ({time.time() - t0:.0f}s)", flush=True)
    R = pd.DataFrame(rows); R.to_csv(RES / "results.csv", index=False, float_format="%.4f"); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); print("\n" + R.round(3).to_string(index=False)); print("->", RES, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dump", "eval"]); ap.add_argument("--backbone", default="uni2-h"); ap.add_argument("--device", default="cuda")
    ap.add_argument("--cap", type=int, default=2000); ap.add_argument("--nk", type=int, default=2); ap.add_argument("--oof", default="MS_bg_oofall"); ap.add_argument("--base", default="MS_bg")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--C", type=float, default=0.01); ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--neg_ratio", type=float, default=4.0, help="số mẫu âm mỗi epoch = neg_ratio x số dương"); ap.add_argument("--hard_w", type=float, default=4.0, help="abmil_hard: trọng số lấy âm = 1 + hard_w x (rank điểm v5)^2")
    a = ap.parse_args(); dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    {"dump": dump, "eval": evaluate}[a.cmd](a, dev)
