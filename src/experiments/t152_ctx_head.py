"""T152 bước 2 · MODULE NGỮ CẢNH TRONG-ẢNH cho head phân lớp của Co-DETR top1 (detector ĐÓNG BĂNG; học trên query đã dump bởi t152_dump_queries.py).
  logit'_q = logit_top1_q + α · gate_q · center(clip·tanh(MLP(/clipLN([e_q, e_q − μ_ảnh, (e_q − μ_ảnh) / σ_ảnh, m_ảnh]))))
    e_q  : đặc trưng 256 chiều của query q ở decoder cuối (thứ cls_branch của top1 nhìn thấy)
    μ, σ : trung bình / độ lệch của e trên MỌI query của ảnh, trọng số = điểm max của top1 (query gần như nền ~ 0)  -> "tế bào này so với các tế bào khác TRONG ẢNH"
    m    : thành phần lớp của ảnh = trung bình trọng số của sigmoid(logit) 8 lớp                               -> ảnh nhiều INFL / NILM / HSIL ...
    gate = max_c sigmoid(logit_top1): query nền (điểm ~ 0) gần như không bị chỉnh -> không sinh FP mới
    keepmax (v2, mặc định): trừ thêm để max_c logit'_q = max_c logit_top1_q -> điểm "có tế bào" + thứ hạng + khử trùng lặp của top1 giữ NGUYÊN, chỉ đổi lớp
    center(·): trừ trung bình theo lớp -> module chỉ PHÂN LẠI giữa các lớp, không đổi mức "có tế bào" (giữ khả năng khử trùng lặp của top1)
    Lớp cuối của MLP khởi tạo 0: lúc đầu Δ = 0 = đúng top1 (α là hệ số học được, khởi tạo 1).
Loss: QFL trên query dương (IoU box 100x100 với GT >= 0.5; mục tiêu = IoU ở lớp GT), như loss gốc của head DINO.
Chế độ dữ liệu (--fit): train = học trên ảnh train (top1 ĐÃ THUỘC ảnh train -> đặc trưng "đẹp" hơn thật); valcv = 5 fold theo slide trên VAL sạch
  (OOF cho val, test = TB 5 model); both = train + 4 fold val.
Ghi Δlogit val (OOF nếu valcv) + test -> <WORK>/t152/delta_<fit>.npz; giải mã ĐÚNG như mmdet (soft-NMS) bằng t152_decode.py, chấm bằng t144_det_compare.py.
Chạy:  python -u src/experiments/t152_ctx_head.py --fit valcv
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage3"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import WORK, OUT, ANN_DIR, CLASSES, images_of, slide_of   # noqa: E402
from t51_submit import official_map   # noqa: E402

NC = len(CLASSES); D = WORK / "t152"


def load(split):
    z = np.load(D / f"dump_{split}.npz", allow_pickle=True)
    return list(z["names"]), z["emb"], z["logit"], z["cxy"]


def img_ctx(E, Z):
    """E (nq, 256) float32, Z (nq, 8) -> đặc trưng (nq, 776)."""
    S = 1 / (1 + np.exp(-Z)); w = S.max(1); w = w / max(w.sum(), 1e-9)
    mu = (w[:, None] * E).sum(0); sd = np.sqrt((w[:, None] * (E - mu) ** 2).sum(0)) + 1e-3; m = (w[:, None] * S).sum(0)
    return np.concatenate([E, E - mu, (E - mu) / sd, np.broadcast_to(m, (len(E), NC))], 1).astype(np.float32)


def iou100(qxy, gxy):
    dx = np.abs(qxy[:, None, 0] - gxy[None, :, 0]); dy = np.abs(qxy[:, None, 1] - gxy[None, :, 1])
    ov = np.clip(100 - dx, 0, None) * np.clip(100 - dy, 0, None); return ov / (20000 - ov)


class Ctx(nn.Module):
    def __init__(self, d=776, h=128, p=0.2, clip=4.0, keepmax=True):
        super().__init__(); self.clip = clip; self.keepmax = keepmax; self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, NC)); self.alpha = nn.Parameter(torch.ones(1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)   # lớp cuối = 0 -> lúc đầu Δ = 0 (= đúng top1) nhưng vẫn có gradient (ReZero α=0 thì MLP không học)

    def forward(self, x, zb):
        r = self.clip * torch.tanh(self.net(x) / self.clip); r = r - r.mean(-1, keepdim=True)          # chặn mềm ±clip logit, chỉ phân lại giữa các lớp
        gate = torch.sigmoid(zb).amax(-1, keepdim=True).detach()                                         # query nền (điểm top1 ~ 0) gần như không bị chỉnh
        d = self.alpha * gate * r
        if self.keepmax:                                                                                 # v2 (T152b): GIỮ NGUYÊN logit lớn nhất của query = điểm "có tế bào"
            d = d - ((zb + d).amax(-1, keepdim=True) - zb.amax(-1, keepdim=True))                        # của top1 -> thứ hạng + khử trùng lặp giữ nguyên, chỉ đổi lớp
        return d


def positives(split, names, E, Z, C):
    gt = pd.read_csv(ANN_DIR / f"{split}.csv"); G = dict(tuple(gt.groupby("image_filename"))); X, Zb, T, I, img = [], [], [], [], []
    for i, n in enumerate(names):
        g = G.get(n)
        if g is None:
            continue
        iou = iou100(C[i], g[["x", "y"]].to_numpy(float)); j = iou.argmax(1); best = iou.max(1); pos = best >= 0.5
        if not pos.any():
            continue
        X.append(img_ctx(E[i].astype(np.float32), Z[i])[pos]); Zb.append(Z[i][pos]); T.append(g["class"].to_numpy()[j[pos]]); I.append(best[pos]); img.append(np.full(pos.sum(), i))
    return np.concatenate(X), np.concatenate(Zb), np.concatenate(T), np.concatenate(I), np.concatenate(img)


def fit(X, Zb, T, I, a, seed):
    torch.manual_seed(seed); m = Ctx(p=a.dropout, clip=a.clip, keepmax=not a.no_keepmax); opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd)
    X, Zb = torch.from_numpy(X), torch.from_numpy(Zb); tgt = torch.zeros(len(T), NC); tgt[torch.arange(len(T)), torch.from_numpy(T).long()] = torch.from_numpy(I).float()
    n = len(T); m.train()
    for _ in range(a.epochs):
        for b in torch.randperm(n).split(a.bs):
            lg = Zb[b] + m(X[b], Zb[b]); t = tgt[b]
            per = (F.binary_cross_entropy_with_logits(lg, t, reduction="none") * (lg.sigmoid() - t).abs().pow(2)).sum(1)
            if a.wpos == "score":                                           # v3 (T152c): ~19 query dương / GT, đa số là bản trùng điểm thấp (không ảnh hưởng mAP)
                w = Zb[b].sigmoid().amax(1) ** a.wpow; loss = (per * w).sum() / w.sum().clamp(min=1e-6)   # -> trọng số theo điểm top1: học sửa query QUAN TRỌNG
            else:
                loss = per.mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


@torch.no_grad()
def delta(models, E, Z):
    x = torch.from_numpy(img_ctx(E.astype(np.float32), Z)); z = torch.from_numpy(Z); return np.mean([mm(x, z).numpy() for mm in models], 0)


def rows(names, Zs, C, keep=None):
    out = []
    for i, n in enumerate(names):
        if keep is not None and n not in keep:
            continue
        s = (1 / (1 + np.exp(-Zs[i]))).reshape(-1); top = np.argsort(-s)[:300]; q, c = top // NC, top % NC
        out.append(pd.DataFrame(dict(image_filename=n, x=C[i][q, 0], y=C[i][q, 1], width=100.0, height=100.0, conf=s[top], **{"class": c})))
    d = pd.concat(out, ignore_index=True)
    return d.sort_values("conf", ascending=False, kind="stable").groupby(["image_filename", "class"]).head(100).reset_index(drop=True)


def mapc(df, gt, cls=None):
    if cls is not None:
        df, gt = df[df["class"] == cls], gt[gt["class"] == cls]
    return official_map(df[["image_filename", "x", "y", "width", "height", "conf", "class"]], gt)["map"]


def main(a):
    t0 = time.time(); torch.set_num_threads(a.threads)
    nv, Ev, Zv, Cv = load("val"); nt, Et, Zt, Ct = load("test")
    gtv = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]; gtv = gtv[gtv.image_filename.isin(set(nv))]
    print(f"[t152] val {len(nv)} ảnh, test {len(nt)} ảnh | fit={a.fit}", flush=True)
    Pv = positives("val", nv, Ev, Zv, Cv)
    Dv = np.zeros_like(Zv); Dt = np.zeros_like(Zt)
    if a.fit in ("train", "both"):
        ntr, Etr, Ztr, Ctr = load("train"); Ptr = positives("train", ntr, Etr, Ztr, Ctr); del Etr
        print(f"   train: {len(Ptr[0])} query dương từ {len(ntr)} ảnh", flush=True)
    if a.fit == "train":
        ms = [fit(*Ptr[:4], a, s) for s in range(a.seeds)]
        print(f"   α học được: {[round(float(m.alpha), 3) for m in ms]}", flush=True)
        for i in range(len(nv)):
            Dv[i] = delta(ms, Ev[i], Zv[i])
        for i in range(len(nt)):
            Dt[i] = delta(ms, Et[i], Zt[i])
    else:                                                                   # valcv / both: 5 fold theo slide trên val
        sl = np.array([slide_of(n) for n in nv]); us = np.array(sorted(set(sl))); rng = np.random.default_rng(0); rng.shuffle(us)
        fold_of = {s: k % 5 for k, s in enumerate(us)}; fimg = np.array([fold_of[s] for s in sl])
        for f in range(5):
            tr = np.isin(Pv[4], np.flatnonzero(fimg != f)); parts = [p[tr] for p in Pv[:4]]
            if a.fit == "both":
                parts = [np.concatenate([q, p]) for q, p in zip(Ptr[:4], parts)]
            ms = [fit(*parts, a, s + 10 * f) for s in range(a.seeds)]
            for i in np.flatnonzero(fimg == f):
                Dv[i] = delta(ms, Ev[i], Zv[i])
            for i in range(len(nt)):
                Dt[i] += delta(ms, Et[i], Zt[i]) / 5
            print(f"   fold {f}: {len(parts[0])} query dương | α {[round(float(m.alpha), 3) for m in ms]}   ({(time.time() - t0) / 60:.1f} phút)", flush=True)
    acc0 = (Pv[1].argmax(1) == Pv[2]).mean()   # chẩn đoán nhanh trên query dương val (OOF nếu valcv)
    Pn = positives("val", nv, Ev, Zv + Dv, Cv); acc1 = (Pn[1].argmax(1) == Pn[2]).mean()
    print(f"\n=== {a.fit}: |Δlogit| TB {np.abs(Dv).mean():.3f} (query điểm > 0.05: {np.abs(Dv[1 / (1 + np.exp(-Zv.max(-1))) > 0.05]).mean():.3f}) | "
          f"đúng lớp trên query dương val: {acc0:.3f} -> {acc1:.3f}", flush=True)
    f = D / f"delta_{a.fit}{a.tag}.npz"; np.savez(f, names_val=np.array(nv), delta_val=Dv.astype(np.float32), names_test=np.array(nt), delta_test=Dt.astype(np.float32))
    print(f"-> {f}  (giải mã: t152_decode.py --delta {f.name} --name t152_{a.fit}{a.tag})", flush=True)
    print(f"=== DONE t152 ({(time.time() - t0) / 60:.1f} phút)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", choices=["train", "valcv", "both"], default="valcv"); ap.add_argument("--tag", default="")
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--bs", type=int, default=1024); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2); ap.add_argument("--dropout", type=float, default=0.2); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--clip", type=float, default=4.0, help="chặn mềm độ chỉnh logit (±clip)"); ap.add_argument("--wpos", choices=["score", "uniform"], default="score", help="trọng số query dương: score = σ(max logit top1)^wpow (v3), uniform = như v2"); ap.add_argument("--wpow", type=float, default=2.0); ap.add_argument("--no_keepmax", action="store_true", help="bản v1 (T152): KHÔNG giữ max logit -> phá thứ hạng"); ap.add_argument("--boot", type=int, default=100); ap.add_argument("--threads", type=int, default=8)
    main(ap.parse_args())
