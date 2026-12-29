"""v6 · BỘ LỌC TẾ BÀO RÁC từ ẢNH XÁM + MASK NHÂN CellposeSAM (không màu nhuộm -> ít phụ thuộc slide). Chỉ dữ liệu RIVA.
Mục tiêu: điểm p_rác_không (= "đây là tế bào thật cần chấm") cho mọi detection, bổ sung cho p_tế_bào (plab) của head nền v5.
Detection rác (mảnh vụn, chất nhầy, tế bào không được gắn nhãn) khác tế bào thật chủ yếu ở KẾT CẤU (ảnh xám) và HÌNH NHÂN (mask).

Mẫu (cùng cách t62 --bg dựng, build_table): detection thật cách GT <= 33 px -> nhãn mềm q = IoU box 100 px với GT; điểm GT -> q = 1;
  detection cách mọi GT > 33 px (lấy ∝ det_score) -> q = 0. Ảnh train chia 5 fold theo slide như v5; val RIVA chỉ để đo.
Đầu vào (--modal): gray = crop --crop px quanh tâm, xám chuẩn hoá -> ResNet-18 ImageNet;
                   mask = crop 2 kênh [mọi nhân | nhân ở tâm] -> CNN nhỏ train từ đầu.  Cùng phép lật / xoay cho cả hai.
Ra: 1 logit (BCE với đích q), sampler 50 % dương / 50 % âm. Chọn bước theo AUC (q >= 0.5 vs nền) trên fold giữ lại.
predict: mọi detection val / test của stage4/pred_<--base>.csv -> thêm cột plab2 (trung bình 5 fold) vào bản sao pred_<--name>.csv;
  in AUC trên val: tế bào thật (đã ghép GT) vs rác (cách mọi GT > 33 px) của plab v5, plab2, và plab · plab2.
  t51 dùng: --plab2_w w -> p_tế_bào = plab^(1 - w) · plab2^w.

Chạy:  python -u src/ablation_study/t71_garbage.py train   --tag gm --modal gray mask
       python -u src/ablation_study/t71_garbage.py predict --tag gm --base MS_bg --name MS_bg_gm
       python src/t51_submit.py --preds MS_bg_gm --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --plab2_w 0 0.25 0.5 0.75
Thử nhỏ:  train --tag smoke --folds 0 --steps 20 --eval_every 10 --device cpu --no_pretrained --workers 0 --limit 400
Kết quả: <RIVA3_WORK>/t71/<tag>/fold{f}.pt, <RIVA3_OUT>/t71_garbage/<tag>_history.csv, <RIVA3_WORK>/stage4/pred_<name>.csv
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from tqdm import tqdm

from config import WORK, OUT, N_FOLDS, SEED, S, ANN_DIR, to_geom
from features import MEAN, STD
from geom import dihedral_tensor, extract_patches
from t62_mslora import build_table, raw_image
from t67_expert import mask_arr, GrayCNN

D_DIR, RES = WORK / "t71", OUT / "t71_garbage"


def gray_in(img, xy, px):
    p, _ = extract_patches(img, xy, px, fill=255.0)
    x = p / 255.0
    g = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1).repeat(1, 3, 1, 1)
    return (g - MEAN) / STD


def mask_in(m, xy, px):
    out = np.zeros((len(xy), 2, px, px), np.float32)
    if m is None:
        return torch.from_numpy(out)
    for k, (cx, cy) in enumerate(xy):
        x0, y0 = int(round(cx - px / 2)), int(round(cy - px / 2))
        sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(S, x0 + px), min(S, y0 + px)
        if sx1 <= sx0 or sy1 <= sy0:
            continue
        w = np.zeros((px, px), np.int64); w[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = m[sy0:sy1, sx0:sx1]
        c = px // 2; i = w[c, c]
        if i == 0:
            mid = w[c - 5:c + 6, c - 5:c + 6]; nz = mid[mid > 0]; i = np.bincount(nz).argmax() if len(nz) else 0
        out[k, 0] = w > 0
        if i > 0:
            out[k, 1] = w == i
    return torch.from_numpy(out)


class MaskNet(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        ch = [2, 32, 64, 128, d]
        self.net = nn.Sequential(*[nn.Sequential(nn.Conv2d(ch[i], ch[i + 1], 3, 2, 1), nn.BatchNorm2d(ch[i + 1]), nn.ReLU(inplace=True),
                                                 nn.Conv2d(ch[i + 1], ch[i + 1], 3, 1, 1), nn.BatchNorm2d(ch[i + 1]), nn.ReLU(inplace=True))
                                   for i in range(4)])

    def forward(self, x):
        return self.net(x).mean((2, 3))


class GarbageNet(nn.Module):
    def __init__(self, modal, pretrained=True):
        super().__init__()
        self.modal = list(modal); dim = 0
        if "gray" in modal:
            self.gray = GrayCNN(256, pretrained); dim += 256
        if "mask" in modal:
            self.mask = MaskNet(128); dim += 128
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, g, m):
        f = []
        if "gray" in self.modal:
            f.append(self.gray(g).mean(1))
        if "mask" in self.modal:
            f.append(self.mask(m))
        return self.head(torch.cat(f, 1))[:, 0]


class CellSet(torch.utils.data.Dataset):
    def __init__(self, t, a, aug):
        self.t, self.a, self.aug = t.reset_index(drop=True), a, aug

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        r = self.t.iloc[i]; xy = np.array([[r.x, r.y]])
        k = int(np.random.randint(8)) if self.aug else 0
        g = gray_in(raw_image(r.image_filename), xy, self.a.crop)[0] if "gray" in self.a.modal else torch.zeros(1)
        m = mask_in(mask_arr(r.image_filename), xy, self.a.crop)[0] if "mask" in self.a.modal else torch.zeros(1)
        if k:
            g = dihedral_tensor(g, k) if g.dim() == 3 else g; m = dihedral_tensor(m, k) if m.dim() == 3 else m
        return g, m, float(r.q)


def auc(pos, neg):
    from sklearn.metrics import roc_auc_score
    if len(pos) < 2 or len(neg) < 2:
        return float("nan")
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


@torch.no_grad()
def infer(model, loader, dev):
    model.eval(); out = []
    for g, m, _ in loader:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out.append(torch.sigmoid(model(g.to(dev), m.to(dev)).float()).cpu())
    model.train()
    return torch.cat(out).numpy()


def train(a, dev):
    tab = build_table(argparse.Namespace(neg_ratio=a.neg_ratio, far_px=33.0, nodes="nodes.csv", bg=True, pos_px=33.0, trainval=False))
    tab = tab[(tab.gid >= -1) | (tab.q >= a.min_q)].reset_index(drop=True)      # mẫu mềm IoU thấp: mơ hồ -> bỏ
    (D_DIR / a.tag).mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    hist = []
    for f in (a.folds or range(N_FOLDS)):
        torch.manual_seed(SEED + f); np.random.seed(SEED + f)
        tr, ho, va = tab[(tab.fold >= 0) & (tab.fold != f)], tab[tab.fold == f], tab[tab.fold == -1]
        if a.limit:
            tr = tr.sample(min(len(tr), a.limit), random_state=SEED); ho = ho.sample(min(len(ho), a.limit), random_state=SEED)
            va = va.sample(min(len(va), a.limit), random_state=SEED)
        else:
            ho = ho.sample(min(len(ho), a.n_eval), random_state=SEED); va = va.sample(min(len(va), a.n_eval), random_state=SEED)
        pos = (tr.q >= 0.5).to_numpy()
        w = np.where(pos, 0.5 / max(1, pos.sum()), 0.5 / max(1, (~pos).sum()))
        samp = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), a.steps * a.bs, replacement=True)
        tl = torch.utils.data.DataLoader(CellSet(tr, a, True), batch_size=a.bs, sampler=samp, num_workers=a.workers, drop_last=True)
        mk = lambda t: torch.utils.data.DataLoader(CellSet(t, a, False), batch_size=256, num_workers=a.workers)
        hl, vl = mk(ho), mk(va)
        print(f"\n== fold {f}: train {len(tr)} ({pos.sum()} dương / {(~pos).sum()} rác) | giữ lại {len(ho)} | val RIVA {len(va)}", flush=True)
        model = GarbageNet(a.modal, not a.no_pretrained).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.1)
        best, t0 = -1.0, time.time()
        for step, (g, m, q) in enumerate(tl, 1):
            g, m, q = g.to(dev), m.to(dev), q.to(dev, torch.float32)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = F.binary_cross_entropy_with_logits(model(g, m).float(), q)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            if step % a.eval_every == 0 or step == a.steps:
                ph, pv = infer(model, hl, dev), infer(model, vl, dev)
                ah = auc(ph[ho.q.to_numpy() >= 0.5], ph[ho.gid.to_numpy() == -1]); av = auc(pv[va.q.to_numpy() >= 0.5], pv[va.gid.to_numpy() == -1])
                hist.append(dict(fold=f, step=step, loss=float(loss.detach()), auc_holdout=ah, auc_val=av))
                tag = ""
                if ah > best:
                    best = ah; tag = " *"
                    torch.save(dict(state=model.state_dict(), modal=a.modal, crop=a.crop, step=step, auc=ah), D_DIR / a.tag / f"fold{f}.pt")
                print(f"   bước {step}/{a.steps} loss {float(loss.detach()):.3f} | AUC thật/rác giữ lại {ah:.4f} | val RIVA {av:.4f} ({time.time() - t0:.0f}s){tag}", flush=True)
        pd.DataFrame(hist).to_csv(RES / f"{a.tag}_history.csv", index=False, float_format="%.4f")
    h = pd.DataFrame(hist)
    if len(h):
        b = h.loc[h.groupby("fold").auc_holdout.idxmax()]
        print(f"\n== {a.tag} ({'+'.join(a.modal)}): AUC thật/rác tại bước chọn, trung bình {len(b)} fold | giữ lại {b.auc_holdout.mean():.4f} | val RIVA {b.auc_val.mean():.4f}")


@torch.no_grad()
def predict(a, dev):
    base = pd.read_csv(WORK / "stage4" / f"pred_{a.base}.csv")
    sel = base.split.isin(a.splits).to_numpy() & ~base.source_gt.astype(bool).to_numpy()
    nodes = base[sel]
    p2, n = np.zeros(len(nodes)), 0
    groups = nodes.groupby("image_filename").indices; xy = nodes[["x", "y"]].to_numpy()
    for f in (a.folds or range(N_FOLDS)):
        ck = torch.load(D_DIR / a.tag / f"fold{f}.pt", map_location="cpu", weights_only=False)
        model = GarbageNet(ck["modal"], pretrained=False).to(dev).eval(); model.load_state_dict(ck["state"])
        for name, idx in tqdm(groups.items(), desc=f"fold model {f} (bước {ck['step']})"):
            img = raw_image(name) if "gray" in ck["modal"] else None
            mk = mask_arr(name) if "mask" in ck["modal"] else None
            for i in range(0, len(idx), a.bs):
                j = idx[i:i + a.bs]
                g = gray_in(img, xy[j], ck["crop"]).to(dev) if img is not None else torch.zeros(len(j), 1, device=dev)
                m = mask_in(mk, xy[j], ck["crop"]).to(dev) if mk is not None or "mask" in ck["modal"] else torch.zeros(len(j), 1, device=dev)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    p2[j] += torch.sigmoid(model(g, m).float()).cpu().numpy()
        n += 1
    p2 /= n
    out = base.copy(); col = np.ones(len(out)); col[np.flatnonzero(sel)] = p2; out["plab2"] = col
    dst = WORK / "stage4" / f"pred_{a.name}.csv"; out.to_csv(dst, index=False, float_format="%.5f")
    # cổng trên val: thật (đã ghép GT) vs rác (cách mọi GT > 33 px); bản trùng gần GT báo riêng
    v = out[(out.split == "val") & ~out.source_gt.astype(bool)].copy()
    if len(v):
        ann = pd.read_csv(ANN_DIR / "val.csv"); gxy = to_geom(ann[["x", "y"]].to_numpy())
        near = np.full(len(v), np.inf)
        for fname, g in v.groupby("image_filename"):
            m = ann.image_filename.to_numpy() == fname
            if m.any():
                near[v.index.get_indexer(g.index)] = cKDTree(gxy[m]).query(g[["x", "y"]].to_numpy())[0]
        real, junk, dup = v.y_label.to_numpy() >= 0, near > 33, (v.y_label.to_numpy() < 0) & (near <= 33)
        rows = []
        for nm, sc in (("plab v5", v.plab.to_numpy()), ("plab2 (xám + mask)", v.plab2.to_numpy()),
                       ("plab · plab2", v.plab.to_numpy() * v.plab2.to_numpy()), ("√(plab · plab2)", np.sqrt(v.plab.to_numpy() * v.plab2.to_numpy())),
                       ("det_score", v.det_score.to_numpy())):
            rows.append(dict(score=nm, auc_real_vs_junk=auc(sc[real], sc[junk]), auc_real_vs_dup=auc(sc[real], sc[dup]),
                             auc_real_vs_junk_det03=auc(sc[real & (v.det_score.to_numpy() >= 0.3)], sc[junk & (v.det_score.to_numpy() >= 0.3)])))
        print(f"\n== CỔNG trên val: {real.sum()} tế bào thật · {junk.sum()} rác (> 33 px) · {dup.sum()} bản trùng (<= 33 px, không ghép)")
        print("   (det03 = chỉ detection det_score >= 0.3, tức rác 'khó' mà detector tự tin)")
        print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(f"-> {dst} (cột plab2; nút ngoài {a.splits} = 1)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--tag", required=True); t.add_argument("--modal", nargs="+", default=["gray", "mask"], choices=["gray", "mask"])
    t.add_argument("--crop", type=int, default=128); t.add_argument("--neg_ratio", type=float, default=1.0)
    t.add_argument("--min_q", type=float, default=0.5, help="mẫu mềm có IoU < min_q (mơ hồ) bị bỏ")
    t.add_argument("--steps", type=int, default=3000); t.add_argument("--bs", type=int, default=128); t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--eval_every", type=int, default=300); t.add_argument("--n_eval", type=int, default=6000)
    t.add_argument("--workers", type=int, default=6); t.add_argument("--no_pretrained", action="store_true"); t.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("predict")
    p.add_argument("--tag", required=True); p.add_argument("--base", default="MS_bg"); p.add_argument("--name", required=True)
    p.add_argument("--splits", nargs="+", default=["val", "test"]); p.add_argument("--bs", type=int, default=256)
    for x in (t, p):
        x.add_argument("--folds", type=int, nargs="*", default=[]); x.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    {"train": train, "predict": predict}[a.cmd](a, dev)
