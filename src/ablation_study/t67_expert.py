"""v6 · HEAD CHUYÊN NHÓM ĐỘ CAO ("hội đồng 3 chuyên gia") đặt SAU model v5 (t62 --bg, ms_bg). Chỉ dữ liệu RIVA.
Model v5 giữ nguyên, kể cả xác suất tổng của nhóm G = {HSIL, ASCH, SCC} (+ ENDO nếu --group có). Head chuyên chỉ CHIA LẠI xác suất
BÊN TRONG nhóm:  p'(c) = p_v5(G) · [(1 - β) · p_v5(c | G) + β · p_chuyên(c)],  c thuộc G;  các lớp ngoài G giữ nguyên.
Khác head phân cấp đã bỏ (t62 --hier): head đó THAY head phẳng; ở đây head phẳng giữ nguyên, chỉ tách lại bên trong nhóm hay nhầm.

3 chuyên gia (--modal, chọn tập con để làm ablation):
  z     UNI2-h + LoRA của v5 (ĐÓNG BĂNG): vector z của fold f (cache t65 cho mẫu train, `dump` cho nút val / test) -> 4 token
  gray  ảnh xám: crop 224 px quanh tâm (cùng crop với v5), xám chuẩn hoá -> ResNet-18 ImageNet (train cùng) -> 7 x 7 token
  mask  mask nhân CellposeSAM: crop 224 px, 2 kênh [mọi nhân | nhân ở tâm] -> CNN nhỏ train từ đầu (ảnh nhị phân, không cần pretrain) -> 7 x 7 token
  Cùng phép lật / xoay cho ảnh xám và mask (z là vector đã pool, không đổi theo hướng).
Hợp nhất HAI CHIỀU (bi-directional cross-modal fusion, kiểu co-attention của ViLBERT / BCMF): mỗi lớp, MỌI luồng cùng lúc hỏi các luồng còn lại
  (s <- s + Attn(Q = s, K = V = các luồng khác)), cập nhật song song từ trạng thái của lớp trước -> không luồng nào chỉ là "người hỏi".
  Pool từng luồng -> u_z, u_gray, u_mask; h = MLP([u_z ‖ u_gray ‖ u_mask]) -> head |G| lớp.
Loss:
  CE (trọng số q của mẫu mềm) với sampler cân bằng lớp trong nhóm
  + --supcon λ: supervised contrastive NHIỀU GÓC NHÌN (Khosla et al. 2020): mỗi tế bào có 1 + số chuyên gia "góc nhìn" (u của từng chuyên gia và h);
    mọi góc nhìn của các tế bào CÙNG nhãn kéo lại gần nhau (kể cả giữa chuyên gia khác nhau -> mô tả của 3 chuyên gia hơi tương đồng),
    khác nhãn đẩy ra xa.
  + --fds: Feature Distribution Smoothing (Yang et al., ICML 2021, "Delving into Deep Imbalanced Regression"): thống kê (trung bình, phương sai)
    của h theo lớp được làm mượt bằng kernel Gauss trên TRỤC THỨ BẬC Bethesda (ORD_TARGET: ASCH 0.90, HSIL 0.95, SCC 1.00, ENDO 0.05) rồi
    hiệu chỉnh h của mẫu train -> lớp hiếm (ASCH) mượn thống kê của lớp kề; ENDO ở xa trên trục nên gần như không bị trộn.
Mẫu train: điểm GT (q = 1) + mẫu mềm của t65 (detection thật gần GT, q = IoU >= --min_q) thuộc nhóm G, ảnh train fold != f.
  LƯU Ý: z của mẫu train là z của model fold f trên chính ảnh nó đã train (in-sample, "sạch" hơn lúc suy luận); chọn bước theo fold f giữ lại
  (OOF, không lệch). So sánh với "v5 gốc" = argmax trong nhóm của logit head gốc trên CÙNG mẫu (in ra cạnh nhau).

Chạy (server, theo thứ tự; cần t65 feats của ms_bg: <RIVA3_WORK>/t65/ms_bg_fold{f}.npz + ms_bg_table.csv):
  python -u src/ablation_study/t67_expert.py dump    --save ms_bg --base MS_bg --splits val test
  python -u src/ablation_study/t67_expert.py train   --save ms_bg --tag z      --modal z
  python -u src/ablation_study/t67_expert.py train   --save ms_bg --tag zgm    --modal z gray mask
  python -u src/ablation_study/t67_expert.py train   --save ms_bg --tag zgm_sc --modal z gray mask --supcon 0.2 --fds
  python -u src/ablation_study/t67_expert.py predict --save ms_bg --tag zgm_sc --base MS_bg --name MS_bg_zgm_sc
  python src/t51_submit.py --preds MS_bg_zgm_sc --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1
Thử nhỏ:  ... --backbone tiny (dump) ; train --steps 20 --eval_every 10 --device cpu --no_pretrained --folds 0
Kết quả: <RIVA3_WORK>/t67/{<save>_nodes.csv, <save>_nodes_fold{f}.npy, <tag>/fold{f}.pt}, <RIVA3_OUT>/t67_expert/<tag>_history.csv,
         <RIVA3_WORK>/stage4/pred_<name>.csv
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from config import WORK, OUT, N_FOLDS, SEED, CLASSES, ORD_TARGET, S, load_mask
from features import MEAN, STD
from geom import dihedral_tensor
from t34_e2e_lora import lora_backbone, reset_lora
from t62_mslora import MSLoRA, make_views, parse_views, raw_image

N_CLS = len(CLASSES)
D_DIR, T65, RES = WORK / "t67", WORK / "t65", OUT / "t67_expert"
MASK_NPY = WORK / "t67" / "mask_npy"
CROP = 224


# ---------------- crop ảnh xám + mask ----------------
def mask_arr(name):
    """Mask instance CellposeSAM (uint16) cache dạng .npy để đọc ngẫu nhiên nhanh; None nếu không có mask."""
    MASK_NPY.mkdir(parents=True, exist_ok=True)
    p = MASK_NPY / (name + ".npy")
    if p.exists():
        return np.load(p, mmap_mode="r")
    m = load_mask(name)
    if m is None:
        return None
    m = m.astype(np.uint16); np.save(p, m)
    return m


def mask_crops(m, xy, px=CROP, out=112):
    """(N, 2, out, out): [mọi nhân | nhân chứa tâm (hoặc nhân phổ biến nhất trong ô 11 px giữa)], crop nguyên pixel (lệch <= 0.5 px)."""
    n = len(xy)
    res = np.zeros((n, 2, px, px), np.float32)
    if m is None:
        return torch.zeros(n, 2, out, out)
    for k, (cx, cy) in enumerate(xy):
        x0, y0 = int(round(cx - px / 2)), int(round(cy - px / 2))
        sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(S, x0 + px), min(S, y0 + px)
        if sx1 <= sx0 or sy1 <= sy0:
            continue
        w = np.zeros((px, px), np.int64)
        w[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = m[sy0:sy1, sx0:sx1]
        c = px // 2
        i = w[c, c]
        if i == 0:
            mid = w[c - 5:c + 6, c - 5:c + 6]; nz = mid[mid > 0]
            i = np.bincount(nz).argmax() if len(nz) else 0
        res[k, 0] = w > 0
        if i > 0:
            res[k, 1] = w == i
    return F.interpolate(torch.from_numpy(res), size=(out, out), mode="area")


def gray_crops(img, xy):
    """(N, 3, 224, 224) ảnh xám (lặp 3 kênh) chuẩn hoá ImageNet, cùng crop với góc nhìn ctx:224:224 của v5."""
    x = make_views(img, xy, [("g", CROP, CROP)])[0]
    g = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1).repeat(1, 3, 1, 1)
    return (g - MEAN) / STD


# ---------------- mô hình ----------------
class MaskCNN(nn.Module):
    def __init__(self, d):
        super().__init__()
        ch = [2, 32, 64, 128, 128]
        self.net = nn.Sequential(*[nn.Sequential(nn.Conv2d(ch[i], ch[i + 1], 3, 2, 1), nn.BatchNorm2d(ch[i + 1]), nn.ReLU(inplace=True),
                                                 nn.Conv2d(ch[i + 1], ch[i + 1], 3, 1, 1), nn.BatchNorm2d(ch[i + 1]), nn.ReLU(inplace=True))
                                   for i in range(4)])                     # 112 -> 7
        self.proj = nn.Linear(128, d)

    def forward(self, x):
        return self.proj(self.net(x).flatten(2).transpose(1, 2))           # (B, 49, d)


class GrayCNN(nn.Module):
    def __init__(self, d, pretrained=True):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        self.body = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.proj = nn.Linear(512, d)

    def forward(self, x):
        return self.proj(self.body(x).flatten(2).transpose(1, 2))          # (B, 49, d)


class BiFusion(nn.Module):
    """Một lớp hợp nhất hai chiều: mọi luồng đồng thời hỏi các luồng còn lại (trạng thái lớp trước), rồi FFN riêng."""
    def __init__(self, names, d, heads=4, drop=0.1):
        super().__init__()
        self.names = names
        self.att = nn.ModuleDict({n: nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True) for n in names})
        self.lq = nn.ModuleDict({n: nn.LayerNorm(d) for n in names}); self.lk = nn.ModuleDict({n: nn.LayerNorm(d) for n in names})
        self.ff = nn.ModuleDict({n: nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
                                 for n in names})

    def forward(self, T):
        if len(self.names) == 1:                                          # một chuyên gia: tự chú ý
            n = self.names[0]; q = self.lq[n](T[n])
            t = T[n] + self.att[n](q, q, q, need_weights=False)[0]
            return {n: t + self.ff[n](t)}
        out = {}
        for n in self.names:
            kv = self.lk[n](torch.cat([T[o] for o in self.names if o != n], 1))
            t = T[n] + self.att[n](self.lq[n](T[n]), kv, kv, need_weights=False)[0]
            out[n] = t + self.ff[n](t)
        return out


class ExpertNet(nn.Module):
    def __init__(self, modal, dz, n_out, d=256, layers=2, pretrained=True):
        super().__init__()
        self.modal = list(modal)
        if "z" in modal:
            self.zin = nn.Sequential(nn.LayerNorm(dz), nn.Linear(dz, 4 * d))
        if "gray" in modal:
            self.gray = GrayCNN(d, pretrained)
        if "mask" in modal:
            self.mask = MaskCNN(d)
        self.pos = nn.Parameter(torch.zeros(1, 49, d)); nn.init.trunc_normal_(self.pos, std=0.02)
        self.memb = nn.ParameterDict({m: nn.Parameter(torch.zeros(1, 1, d)) for m in modal})
        self.fuse = nn.ModuleList([BiFusion(self.modal, d) for _ in range(layers)])
        self.mix = nn.Sequential(nn.LayerNorm(d * len(modal)), nn.Linear(d * len(modal), d), nn.GELU(), nn.Linear(d, d))
        self.head = nn.Linear(d, n_out)
        self.proj = nn.ModuleDict({m: nn.Linear(d, 128) for m in self.modal + ["h"]})
        self.d = d

    def forward(self, z=None, gray=None, mask=None):
        T = {}
        if "z" in self.modal:
            T["z"] = self.zin(z).view(len(z), 4, self.d)
        if "gray" in self.modal:
            T["gray"] = self.gray(gray) + self.pos
        if "mask" in self.modal:
            T["mask"] = self.mask(mask) + self.pos
        T = {m: t + self.memb[m] for m, t in T.items()}
        for blk in self.fuse:
            T = blk(T)
        U = {m: T[m].mean(1) for m in self.modal}
        h = self.mix(torch.cat([U[m] for m in self.modal], 1))
        return h, U

    def embed(self, h, U):
        """Các 'góc nhìn' chuẩn hoá cho SupCon: mỗi chuyên gia + bản hợp nhất."""
        return torch.stack([F.normalize(self.proj[m](U[m]), dim=1) for m in self.modal] + [F.normalize(self.proj["h"](h), dim=1)], 1)


def supcon(E, y, t=0.1):
    """Supervised contrastive nhiều góc nhìn (Khosla 2020). E: (B, V, 128) đã chuẩn hoá; y: (B,)."""
    B, V, _ = E.shape
    X = E.reshape(B * V, -1); Y = y.repeat_interleave(V)
    sim = X @ X.T / t
    eye = torch.eye(B * V, device=X.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    pos = (Y[:, None] == Y[None]) & ~eye
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    return -((logp * pos).sum(1) / pos.sum(1).clamp(min=1)).mean()


class FDS(nn.Module):
    """Làm mượt thống kê đặc trưng theo lớp trên trục thứ bậc (FDS, Yang 2021), EMA theo batch."""
    def __init__(self, d, ords, sigma=0.05, mom=0.9):
        super().__init__()
        o = torch.as_tensor(ords, dtype=torch.float32)
        K = torch.exp(-(o[:, None] - o[None]) ** 2 / (2 * sigma ** 2)); self.register_buffer("K", K / K.sum(1, keepdim=True))
        self.register_buffer("mu", torch.zeros(len(ords), d)); self.register_buffer("var", torch.ones(len(ords), d))
        self.register_buffer("seen", torch.zeros(len(ords))); self.mom = mom

    @torch.no_grad()
    def update(self, h, y):
        for c in y.unique():
            hc = h[y == c]
            if len(hc) < 2:
                continue
            m = self.mom if self.seen[c] > 0 else 0.0
            self.mu[c] = m * self.mu[c] + (1 - m) * hc.mean(0); self.var[c] = m * self.var[c] + (1 - m) * hc.var(0)
            self.seen[c] = 1

    def forward(self, h, y):
        mu_s, var_s = self.K @ self.mu, self.K @ self.var
        return (h - self.mu[y]) / (self.var[y] + 1e-5).sqrt() * (var_s[y] + 1e-5).sqrt() + mu_s[y]


# ---------------- dữ liệu train ----------------
class CellSet(torch.utils.data.Dataset):
    def __init__(self, tab, Z, modal, aug):
        self.t, self.Z, self.modal, self.aug = tab.reset_index(drop=True), Z, modal, aug

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        r = self.t.iloc[i]
        xy = np.array([[r.x, r.y]])
        k = int(np.random.randint(8)) if self.aug else 0
        out = [torch.as_tensor(self.Z[r.zi], dtype=torch.float32)]
        if "gray" in self.modal:
            g = gray_crops(raw_image(r.image_filename), xy)[0]
            out.append(dihedral_tensor(g, k) if k else g)
        else:
            out.append(torch.zeros(1))
        if "mask" in self.modal:
            mk = mask_crops(mask_arr(r.image_filename), xy)[0]
            out.append(dihedral_tensor(mk, k) if k else mk)
        else:
            out.append(torch.zeros(1))
        return (*out, int(r.yg), float(r.q))


def load_fold(a, f, gidx):
    tab = pd.read_csv(T65 / f"{a.save}_table.csv")
    d = np.load(T65 / f"{a.save}_fold{f}.npz")
    tab["zi"] = np.arange(len(tab))
    keep = tab.label.isin(gidx) & ((tab.gid >= 0) | ((tab.gid == -2) & (tab.q >= a.min_q)))
    if a.limit_images:
        ims = set(sorted(tab.image_filename.unique())[:a.limit_images]); keep &= tab.image_filename.isin(ims)
    tab = tab[keep].copy()
    tab["yg"] = tab.label.map({c: i for i, c in enumerate(gidx)}).astype(int)
    return tab, d["Z"], d["L"]


def macro_f1(y, p, n):
    f = []
    for c in range(n):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        f.append(2 * tp / max(1, 2 * tp + fp + fn) if (y == c).any() else np.nan)
    return float(np.nanmean(f)) if np.isfinite(f).any() else np.nan, f


@torch.no_grad()
def infer(model, loader, dev):
    model.eval(); P = []
    for z, g, m, _, _ in loader:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            h, _ = model(z.to(dev), g.to(dev), m.to(dev))
            P.append(torch.softmax(model.head(h).float(), 1).cpu())
    model.train()
    return torch.cat(P).numpy()


def train(a, dev):
    gidx = [CLASSES.index(c) for c in a.group]; ng = len(gidx)
    (D_DIR / a.tag).mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    hist = []
    for f in (a.folds or range(N_FOLDS)):
        torch.manual_seed(SEED + f); np.random.seed(SEED + f)
        tab, Z, L = load_fold(a, f, gidx)
        tr, ho, va = tab[(tab.fold >= 0) & (tab.fold != f)], tab[(tab.fold == f) & (tab.gid >= 0)], tab[(tab.fold == -1) & (tab.gid >= 0)]
        print(f"\n== fold {f}: train {len(tr)} ({(tr.gid >= 0).sum()} GT + {(tr.gid == -2).sum()} mềm) | giữ lại {len(ho)} | val RIVA {len(va)} | "
              + " ".join(f"{c}:{int((tr.yg == i).sum())}" for i, c in enumerate(a.group)), flush=True)
        orig = {}
        for s, t in (("holdout", ho), ("valRIVA", va)):                   # mốc: head gốc của v5, argmax trong nhóm
            if len(t):
                orig[s] = macro_f1(t.yg.to_numpy(), L[t.zi.to_numpy()][:, gidx].argmax(1), ng)
                print(f"   v5 gốc trong nhóm | {s}: macro-F1 {orig[s][0]:.4f} | " + " ".join(f"{c} {v:.3f}" for c, v in zip(a.group, orig[s][1])))
        mk = lambda t, aug, sh: torch.utils.data.DataLoader(CellSet(t, Z, a.modal, aug), batch_size=a.bs, shuffle=sh, num_workers=a.workers,
                                                            drop_last=sh, persistent_workers=a.workers > 0)
        w = (1.0 / tr.yg.map(tr.yg.value_counts())).to_numpy().copy()            # sampler cân bằng lớp trong nhóm
        samp = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), a.steps * a.bs, replacement=True)
        tl = torch.utils.data.DataLoader(CellSet(tr, Z, a.modal, True), batch_size=a.bs, sampler=samp, num_workers=a.workers, drop_last=True)
        hl, vl = mk(ho, False, False), (mk(va, False, False) if len(va) else None)
        model = ExpertNet(a.modal, Z.shape[1], ng, a.d, a.layers, not a.no_pretrained).to(dev)
        fds = FDS(a.d, ORD_TARGET[gidx]).to(dev) if a.fds else None
        opt = torch.optim.AdamW([{"params": [p for n, p in model.named_parameters() if n.startswith("gray.body")], "lr": a.lr_cnn},
                                 {"params": [p for n, p in model.named_parameters() if not n.startswith("gray.body")], "lr": a.lr}], weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr_cnn, a.lr], total_steps=a.steps, pct_start=0.1)
        best, t0 = (-1.0, 0), time.time()
        for step, (z, g, m, y, q) in enumerate(tl, 1):
            z, g, m, y, q = z.to(dev), g.to(dev), m.to(dev), y.to(dev), q.to(dev, torch.float32)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                h, U = model(z, g, m)
                h = h.float()
                if fds is not None:
                    fds.update(h.detach(), y)
                    if step > a.fds_warm:
                        h = fds(h, y)
                loss = (F.cross_entropy(model.head(h).float(), y, reduction="none") * q).sum() / q.sum()
                if a.supcon:
                    loss = loss + a.supcon * supcon(model.embed(h, {k: u.float() for k, u in U.items()}), y)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
            if step % a.eval_every == 0 or step == a.steps:
                ph = infer(model, hl, dev); fh, ch = macro_f1(ho.yg.to_numpy(), ph.argmax(1), ng)
                fv, cv = macro_f1(va.yg.to_numpy(), infer(model, vl, dev).argmax(1), ng) if vl else (np.nan, [])
                hist.append(dict(fold=f, step=step, loss=float(loss.detach()), holdout_f1=fh, valRIVA_f1=fv, **{f"ho_{c}": v for c, v in zip(a.group, ch)},
                                 **{f"va_{c}": v for c, v in zip(a.group, cv)}))
                tag = ""
                if fh > best[0]:
                    best = (fh, step); tag = " *"
                    torch.save(dict(state=model.state_dict(), modal=a.modal, group=a.group, dz=Z.shape[1], d=a.d, layers=a.layers, step=step,
                                    holdout_f1=fh), D_DIR / a.tag / f"fold{f}.pt")
                print(f"   bước {step}/{a.steps} loss {float(loss.detach()):.3f} | giữ lại macro-F1 {fh:.4f} (v5 gốc {orig['holdout'][0]:.4f}) | "
                      f"val RIVA {fv:.4f} (v5 gốc {orig.get('valRIVA', (np.nan,))[0]:.4f}) | " + " ".join(f"{c} {v:.3f}" for c, v in zip(a.group, ch))
                      + f" ({time.time() - t0:.0f}s){tag}", flush=True)
        print(f"-> fold {f}: chọn bước {best[1]} (giữ lại macro-F1 {best[0]:.4f})")
        pd.DataFrame(hist).to_csv(RES / f"{a.tag}_history.csv", index=False, float_format="%.4f")
    h = pd.DataFrame(hist)
    if len(h):
        b = h.loc[h.groupby("fold").holdout_f1.idxmax()]
        print(f"\n== {a.tag} ({'+'.join(a.modal)}{' +supcon' if a.supcon else ''}{' +fds' if a.fds else ''}): trung bình {len(b)} fold tại bước chọn | "
              f"giữ lại macro-F1 {b.holdout_f1.mean():.4f} | val RIVA {b.valRIVA_f1.mean():.4f}")
        print(b[[c for c in b.columns if c.startswith(("ho_", "va_"))]].mean().round(3).to_string())


# ---------------- dump z cho nút val / test ----------------
def base_probs(name):
    d = pd.read_csv(WORK / "stage4" / f"pred_{name}.csv")
    Lg = d[[f"logit_{c}" for c in range(N_CLS)]].to_numpy()
    P = np.exp(Lg - Lg.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    return d, P


def dump(a, dev):
    D_DIR.mkdir(parents=True, exist_ok=True)
    gidx = [CLASSES.index(c) for c in a.group]
    d, P = base_probs(a.base)
    sel = d.split.isin(a.splits).to_numpy() & ~d.source_gt.astype(bool).to_numpy() & (P[:, gidx].sum(1) >= a.min_pg)
    nodes = d.loc[sel, ["node_id", "image_filename", "x", "y"]].reset_index(drop=True)
    nodes.to_csv(D_DIR / f"{a.save}_nodes.csv", index=False)
    print(f"{len(nodes)} / {len(d)} nút có p(nhóm) >= {a.min_pg} ({nodes.image_filename.nunique()} ảnh)", flush=True)
    folds = a.folds or range(N_FOLDS)
    c0 = torch.load(WORK / a.save / f"fold{folds[0]}.pt", map_location="cpu", weights_only=False)
    views = parse_views(c0["views"])
    bb = lora_backbone(a.backbone or c0["backbone"], dev, c0["rank"], ckpt=False)
    model = MSLoRA(bb, len(views), c0["hier"], c0["obj"], c0.get("obj_mlp", False), c0.get("bg", False)).to(dev).eval()
    groups = nodes.groupby("image_filename").indices; xy = nodes[["x", "y"]].to_numpy()
    for f in folds:
        ck = torch.load(WORK / a.save / f"fold{f}.pt", map_location="cpu", weights_only=False)
        reset_lora(bb, ck["lora"]); model.load_state_dict(ck["heads"], strict=False)
        Z = None
        for name, idx in tqdm(groups.items(), desc=f"fold model {f}"):
            img = raw_image(name)
            for i in range(0, len(idx), a.bs):
                j = idx[i:i + a.bs]
                xs = [x.to(dev) for x in make_views(img, xy[j], views)]
                with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    z = model.norm(model.encode(xs)).float()
                if Z is None:
                    Z = np.lib.format.open_memmap(D_DIR / f"{a.save}_nodes_fold{f}.npy", "w+", np.float16, (len(nodes), z.shape[1]))
                Z[j] = z.cpu().numpy()
        Z.flush(); print(f"-> fold {f}: {D_DIR / f'{a.save}_nodes_fold{f}.npy'}", flush=True)


# ---------------- predict ----------------
@torch.no_grad()
def predict(a, dev):
    nodes = pd.read_csv(D_DIR / f"{a.save}_nodes.csv")
    d, P = base_probs(a.base)
    Pe, n = np.zeros((len(nodes), 0)), 0
    groups = nodes.groupby("image_filename").indices; xy = nodes[["x", "y"]].to_numpy()
    for f in (a.folds or range(N_FOLDS)):
        ck = torch.load(D_DIR / a.tag / f"fold{f}.pt", map_location="cpu", weights_only=False)
        group = ck["group"]; gidx = [CLASSES.index(c) for c in group]
        model = ExpertNet(ck["modal"], ck["dz"], len(group), ck["d"], ck["layers"], pretrained=False).to(dev).eval()
        model.load_state_dict(ck["state"])
        Z = np.load(D_DIR / f"{a.save}_nodes_fold{f}.npy", mmap_mode="r")
        if Pe.shape[1] == 0:
            Pe = np.zeros((len(nodes), len(group)))
        for name, idx in tqdm(groups.items(), desc=f"fold model {f} (bước {ck['step']})"):
            img = raw_image(name) if "gray" in ck["modal"] else None
            mk = mask_arr(name) if "mask" in ck["modal"] else None
            for i in range(0, len(idx), a.bs):
                j = idx[i:i + a.bs]
                z = torch.as_tensor(np.asarray(Z[j]), dtype=torch.float32, device=dev)
                g = gray_crops(img, xy[j]).to(dev) if img is not None else None
                m = mask_crops(mk, xy[j]).to(dev) if "mask" in ck["modal"] else None
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    h, _ = model(z, g, m)
                    Pe[j] += torch.softmax(model.head(h).float(), 1).cpu().numpy()
        n += 1
    Pe /= n
    pos = pd.Series(np.arange(len(d)), index=d.node_id.to_numpy())[nodes.node_id.to_numpy()].to_numpy()
    Pn = P.copy()
    pg = P[pos][:, gidx].sum(1, keepdims=True)
    cond = P[pos][:, gidx] / np.clip(pg, 1e-12, None)
    Pn[np.ix_(pos, gidx)] = pg * ((1 - a.beta) * cond + a.beta * Pe)
    out = d.copy()
    out[[f"logit_{c}" for c in range(N_CLS)]] = np.log(Pn + 1e-8)
    dst = WORK / "stage4" / f"pred_{a.name}.csv"; out.to_csv(dst, index=False, float_format="%.5f")
    ch = (Pn[pos].argmax(1) != P[pos].argmax(1)).mean()
    print(f"{len(pos)} nút được chia lại xác suất trong nhóm {group} (β = {a.beta}); argmax đổi ở {ch:.1%} số nút -> {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("dump", "train", "predict"):
        p = sub.add_parser(name)
        p.add_argument("--save", default="ms_bg", help="thí nghiệm t62 (checkpoint LoRA + cache t65)")
        p.add_argument("--group", nargs="+", default=["HSIL", "ASCH", "SCC"])
        p.add_argument("--folds", type=int, nargs="*", default=[]); p.add_argument("--device", default="cuda")
        p.add_argument("--bs", type=int, default=64)
        if name == "dump":
            p.add_argument("--base", default="MS_bg"); p.add_argument("--splits", nargs="+", default=["val", "test"])
            p.add_argument("--min_pg", type=float, default=0.02, help="chỉ nút có p_v5(nhóm) >= mức này (các nút khác p(nhóm) ~ 0, không đáng chia lại)")
            p.add_argument("--backbone", default="", help="'tiny' để thử nhỏ")
        if name == "train":
            p.add_argument("--tag", required=True); p.add_argument("--modal", nargs="+", default=["z", "gray", "mask"], choices=["z", "gray", "mask"])
            p.add_argument("--supcon", type=float, default=0.0); p.add_argument("--fds", action="store_true"); p.add_argument("--fds_warm", type=int, default=200)
            p.add_argument("--min_q", type=float, default=0.6, help="mẫu mềm của t65 có IoU >= min_q mới dùng")
            p.add_argument("--steps", type=int, default=2000); p.add_argument("--eval_every", type=int, default=200)
            p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--lr_cnn", type=float, default=1e-4)
            p.add_argument("--d", type=int, default=256); p.add_argument("--layers", type=int, default=2)
            p.add_argument("--workers", type=int, default=6); p.add_argument("--no_pretrained", action="store_true")
            p.add_argument("--limit_images", type=int, default=0)
        if name == "predict":
            p.add_argument("--tag", required=True); p.add_argument("--base", default="MS_bg"); p.add_argument("--name", required=True)
            p.add_argument("--beta", type=float, default=1.0, help="1 = thay hẳn p(c | nhóm) bằng head chuyên; 0.5 = trộn đều với v5")
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    {"dump": dump, "train": train, "predict": predict}[a.cmd](a, dev)
