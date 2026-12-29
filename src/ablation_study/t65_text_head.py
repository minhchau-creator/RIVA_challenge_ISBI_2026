"""Smoke test kiểu CytoSPM: thay head Linear 9 lớp của t62 --bg bằng head SO KHỚP VĂN BẢN (BioMedCLIP đóng băng), trên đặc trưng
đã đóng băng của 5 model ms_bg -> xem prompt hình thái Bethesda có giúp lớp khó (HSIL, ASCH, SCC, ASCUS) và lọc nền không.

Biến thể head (train trên cùng đặc trưng z, cùng loss CE mềm 9 lớp, cùng sampler như t62 --bg):
  orig    head gốc của ms_bg (train chung với LoRA) — mốc tham chiếu, không train lại
  linear  Linear(z) -> 9 lớp, train lại trên z đóng băng — mốc công bằng cho các head chữ
  text8   8 lớp Bethesda bằng chữ, NỀN = vector tự học
  text9   cả 9 lớp bằng chữ (NỀN = prompt rác: debris, hồng cầu, nền trống ...)
  hybrid  như text8 + λ · max_j v·b_j(prompt rác) cho lớp NỀN
Điểm lớp c (bản giản lược của CytoSPM, chọn top-P/top-Q làm mềm bằng softmax):
  v = norm(W z);  s(v, c) = v·t_c + λ1 · Σ_j α_j v·b_j^c + λ2 · max_j v·b_j^c,  α = softmax_j(10 · v·b_j^c)
  logit = exp(τ) · s + bias_c ; t_c = embedding tên lớp, b_j^c = embedding prompt hình thái (BioMedCLIP, đóng băng)

Chạy (theo thứ tự):
  python src/ablation_study/t65_text_head.py text                 # cần open_clip_torch + transformers + mạng tới HuggingFace
  python src/ablation_study/t65_text_head.py feats --save ms_bg   # z của 5 model fold (GT + mẫu mềm + nền)
  python src/ablation_study/t65_text_head.py heads --save ms_bg   # train / đo 5 biến thể x 5 fold
Thử nhỏ:  text --dummy ; feats --save smoke_bg --folds 0 --limit_images 6 --n_soft 300 --device cpu ; heads --save smoke_bg --folds 0 --steps 40 --device cpu
Kết quả: <RIVA3_WORK>/t65/{text.npz, <save>_table.csv, <save>_fold{f}.npz} ; <RIVA3_OUT>/t65_text_head/<save>_results.csv
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, N_FOLDS, SEED, CLASSES
from t34_e2e_lora import lora_backbone, reset_lora
from t62_mslora import MSLoRA, build_table, make_views, parse_views, raw_image, scores, RAW_DIR, N_CLS

D_DIR, RES = WORK / "t65", OUT / "t65_text_head"
HUB = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
TEMPLATE = "a Pap smear cytology image of {}"
VARIANTS = ["orig", "linear", "text8", "text9", "hybrid"]

# tên lớp + prompt hình thái theo tiêu chí Bethesda (tiếng Anh: BioMedCLIP học trên PubMed)
PROMPTS = {
    "NILM": ("a normal superficial or intermediate squamous cell, negative for intraepithelial lesion", [
        "a large polygonal squamous cell with abundant cytoplasm", "a small pyknotic or vesicular nucleus",
        "a low nuclear-to-cytoplasmic ratio", "smooth nuclear membrane and fine evenly distributed chromatin",
        "pink or blue-green cytoplasm of a mature squamous cell"]),
    "ENDO": ("a cluster of endometrial cells", [
        "a tight three-dimensional ball-like cluster of small cells", "small round nuclei with scant cytoplasm",
        "crowded overlapping cells with indistinct cell borders", "small dark nuclei the size of an intermediate cell nucleus",
        "cells with small vacuoles in scant cytoplasm"]),
    "INFL": ("inflammatory cells such as neutrophils and lymphocytes", [
        "small cells with segmented lobulated nuclei", "many neutrophils clustered together", "small round lymphocytes with scant cytoplasm",
        "inflammatory exudate obscuring the squamous cells", "tiny cells much smaller than squamous cells"]),
    "ASCUS": ("atypical squamous cells of undetermined significance", [
        "a mature squamous cell with a slightly enlarged nucleus", "nuclear enlargement two to three times an intermediate cell nucleus",
        "slight hyperchromasia with smooth nuclear contour", "changes suggestive of but insufficient for a low-grade lesion",
        "mild nuclear atypia in a superficial squamous cell"]),
    "LSIL": ("a low-grade squamous intraepithelial lesion cell", [
        "a koilocyte with a sharply defined perinuclear halo", "binucleated squamous cell with enlarged nuclei",
        "an enlarged hyperchromatic nucleus in a mature squamous cell", "wrinkled raisinoid nuclear membrane",
        "abundant cytoplasm with a cleared perinuclear cavity"]),
    "HSIL": ("a high-grade squamous intraepithelial lesion cell", [
        "a small immature cell with a high nuclear-to-cytoplasmic ratio", "a hyperchromatic nucleus with coarse granular chromatin",
        "irregular nuclear membrane with notches and grooves", "scant dense metaplastic cytoplasm",
        "syncytial hyperchromatic crowded groups of small cells"]),
    "ASCH": ("atypical squamous cells, cannot exclude a high-grade lesion", [
        "a small metaplastic cell with an increased nuclear-to-cytoplasmic ratio", "a mildly hyperchromatic nucleus in an immature cell",
        "changes suggestive of but insufficient for a high-grade lesion", "atypical immature squamous metaplastic cells",
        "sparse small atypical cells with dark nuclei"]),
    "SCC": ("a squamous cell carcinoma cell", [
        "a keratinized cell with dense orange cytoplasm", "a bizarre tadpole-shaped or spindle-shaped tumor cell",
        "a dark opaque pyknotic nucleus with irregular shape", "marked pleomorphism in cell size and shape",
        "tumor diathesis with necrotic debris and old blood"]),
}
BG = ("no cell of interest, only background", [
    "acellular cell debris and fragments", "red blood cells", "an empty slide background", "out-of-focus blurry material",
    "mucus strands and amorphous material", "the edge of a cell, not its center"])


# ---------------- 1. embedding văn bản ----------------
def cmd_text(a):
    D_DIR.mkdir(parents=True, exist_ok=True)
    groups = [PROMPTS[c] for c in CLASSES] + [BG]
    if a.dummy:                                                            # chỉ để chạy thử code khi không có BioMedCLIP
        g = torch.Generator().manual_seed(SEED)
        enc = lambda txt: F.normalize(torch.randn(len(txt), 512, generator=g), dim=-1)
    else:
        import open_clip
        model, _ = open_clip.create_model_from_pretrained(HUB)
        tok = open_clip.get_tokenizer(HUB)
        model.eval()

        @torch.no_grad()
        def enc(txt):
            return F.normalize(model.encode_text(tok([TEMPLATE.format(t) for t in txt], context_length=256)).float(), dim=-1)
    names = torch.cat([enc([n]) for n, _ in groups])                                         # (9, E)
    Q = max(len(p) for _, p in groups)
    bank, mask = torch.zeros(len(groups), Q, names.shape[1]), torch.zeros(len(groups), Q, dtype=torch.bool)
    for i, (_, ps) in enumerate(groups):
        bank[i, :len(ps)] = enc(ps); mask[i, :len(ps)] = True
    np.savez(D_DIR / "text.npz", names=names.numpy(), bank=bank.numpy(), mask=mask.numpy(), dummy=a.dummy)
    sim = names[:N_CLS] @ names[:N_CLS].T
    print("cosine giữa embedding tên 8 lớp (cao = chữ khó tách):")
    print(pd.DataFrame(sim.numpy(), index=CLASSES, columns=CLASSES).round(2).to_string())
    print(f"-> {D_DIR / 'text.npz'} ({len(groups)} nhóm, tối đa {Q} prompt, {names.shape[1]} chiều{', GIẢ' if a.dummy else ''})")


# ---------------- 2. đặc trưng z của các model fold ----------------
@torch.no_grad()
def cmd_feats(a):
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    D_DIR.mkdir(parents=True, exist_ok=True); RAW_DIR.mkdir(parents=True, exist_ok=True)
    tab = build_table(argparse.Namespace(neg_ratio=1.0, far_px=33.0, nodes=a.nodes, bg=True, pos_px=33.0))
    rng = np.random.default_rng(SEED)
    soft = tab[tab.gid == -2]
    soft = soft.iloc[rng.choice(len(soft), min(len(soft), a.n_soft), replace=False)]
    tab = pd.concat([tab[tab.gid >= -1], soft]).reset_index(drop=True)
    if a.limit_images:
        keep = set()
        for f in sorted(tab.fold.unique()):
            keep |= set(sorted(tab[tab.fold == f].image_filename.unique())[:a.limit_images])
        tab = tab[tab.image_filename.isin(keep)].reset_index(drop=True)
    tab.to_csv(D_DIR / f"{a.save}_table.csv", index=False, float_format="%.4f")
    print(f"bảng: {len(tab)} mẫu | GT {int((tab.gid >= 0).sum())} · mẫu mềm {int((tab.gid == -2).sum())} · nền {int((tab.gid == -1).sum())}")
    cks = {f: torch.load(WORK / a.save / f"fold{f}.pt", map_location="cpu", weights_only=False) for f in (a.folds or range(N_FOLDS))}
    c0 = next(iter(cks.values())); views = parse_views(c0["views"])
    bb = lora_backbone(c0["backbone"], dev, c0["rank"], ckpt=False)
    model = MSLoRA(bb, len(views), c0["hier"], c0["obj"], c0.get("obj_mlp", False), c0.get("bg", False)).to(dev).eval()
    groups = tab.groupby("image_filename").indices
    xy = tab[["x", "y"]].to_numpy()
    for f, ck in cks.items():
        reset_lora(bb, ck["lora"]); model.load_state_dict(ck["heads"], strict=False)
        Z, L, t0 = None, None, time.time()
        for name, idx in tqdm(groups.items(), desc=f"fold {f} (bước {ck['step']})"):
            img = raw_image(name)
            for i in range(0, len(idx), a.bs):
                j = idx[i:i + a.bs]
                xs = [x.to(dev) for x in make_views(img, xy[j], views)]
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    z = model.norm(model.encode(xs)).float()
                    lg = model.cls(z).float()
                if Z is None:
                    Z, L = np.zeros((len(tab), z.shape[1]), np.float16), np.zeros((len(tab), lg.shape[1]), np.float32)
                Z[j], L[j] = z.cpu().numpy(), lg.cpu().numpy()
        np.savez(D_DIR / f"{a.save}_fold{f}.npz", Z=Z, L=L)
        print(f"-> fold {f}: z {Z.shape} ({time.time() - t0:.0f}s) -> {D_DIR / f'{a.save}_fold{f}.npz'}")


# ---------------- 3. các head ----------------
class LinearHead(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.fc = nn.Linear(D, N_CLS + 1)

    def forward(self, z):
        return self.fc(z)


class TextHead(nn.Module):
    """bg = 'learned' (text8) | 'prompt' (text9) | 'hybrid'."""

    def __init__(self, D, txt, bg):
        super().__init__()
        names, bank, mask = (torch.as_tensor(txt[k]) for k in ("names", "bank", "mask"))
        n = N_CLS + (bg == "prompt")                                       # số nhóm chấm bằng 3 hạng chữ
        self.register_buffer("names", names[:n]); self.register_buffer("bank", bank[:n]); self.register_buffer("mask", mask[:n])
        self.register_buffer("bg_bank", bank[N_CLS]); self.register_buffer("bg_mask", mask[N_CLS])
        self.bg = bg
        self.proj = nn.Linear(D, names.shape[1])
        self.tau = nn.Parameter(torch.tensor(math.log(10.0)))
        self.l1, self.l2, self.l3 = (nn.Parameter(torch.tensor(1.0)) for _ in range(3))
        self.bias = nn.Parameter(torch.zeros(N_CLS + 1))
        if bg != "prompt":
            self.w_bg = nn.Parameter(torch.randn(names.shape[1]) * 0.02)

    def forward(self, z):
        v = F.normalize(self.proj(z), dim=-1)
        sim = torch.einsum("be,cqe->bcq", v, self.bank).masked_fill(~self.mask, -1e4)          # (B, nhóm, Q)
        a = torch.softmax(10.0 * sim, -1)
        s = v @ self.names.T + self.l1 * (a * sim.clamp(min=-1)).sum(-1) + self.l2 * sim.max(-1).values
        if self.bg != "prompt":
            s_bg = v @ F.normalize(self.w_bg, dim=0)
            if self.bg == "hybrid":
                s_bg = s_bg + self.l3 * (v @ self.bg_bank[self.bg_mask].T).max(-1).values
            s = torch.cat([s, s_bg[:, None]], 1)
        return self.tau.exp() * s + self.bias


def make_head(kind, D, txt):
    return LinearHead(D) if kind == "linear" else TextHead(D, txt, {"text8": "learned", "text9": "prompt", "hybrid": "hybrid"}[kind])


def soft_loss(logit, y, q):
    """CE mềm 9 lớp như t62 --bg: q · lớp + (1 - q) · nền; mẫu nền (y = -1) -> nền."""
    lp = F.log_softmax(logit.float(), 1); pos = y >= 0
    yc = y.clamp(min=0)
    return -(q * lp.gather(1, yc[:, None])[:, 0] * pos + (1 - q * pos) * lp[:, N_CLS]).mean()


def class_ap(P, Y, G):
    """AP từng lớp của xếp hạng p(lớp) trên điểm GT + điểm nền (gần với cách bộ chấm xếp hạng dự đoán của 1 lớp)."""
    from sklearn.metrics import average_precision_score
    m = (G >= 0) | (Y < 0)
    out = {}
    for c, name in enumerate(CLASSES):
        yt = (Y[m] == c)
        out[f"AP_{name}"] = float(average_precision_score(yt, P[m, c])) if yt.any() else float("nan")
    return out


def evaluate(logit, tab_s):
    p9 = torch.softmax(torch.as_tensor(logit, dtype=torch.float32), 1).numpy()
    P = p9[:, :N_CLS]; Y, G = tab_s.label.to_numpy(), tab_s.gid.to_numpy()
    s = scores(P, P.sum(1), Y, G)
    ap = class_ap(P, Y, G)
    return dict(macro_f1=s["macro_f1"], auc_bg=s["auc_obj"], mAP_proxy=float(np.nanmean(list(ap.values()))),
                **{k: v for k, v in s.items() if k.startswith("F1_")}, **ap)


def train_head(kind, Z, tab, tr, ho, txt, a, dev):
    torch.manual_seed(SEED)
    D = Z.shape[1]
    head = make_head(kind, D, txt).to(dev)
    Zt = torch.as_tensor(Z[tr], dtype=torch.float32, device=dev)
    y = torch.as_tensor(tab.label.to_numpy()[tr], device=dev); q = torch.as_tensor(tab.q.to_numpy(np.float32)[tr], device=dev)
    gid = tab.gid.to_numpy()[tr]
    pools, wts = [], []                                                    # sampler như t62: 8 lớp đều nhau + neg_frac nền
    for c in list(range(N_CLS)) + [-1]:
        idx = np.flatnonzero(tab.label.to_numpy()[tr] == c)
        if not len(idx):
            continue
        w = np.ones(len(idx))
        soft = gid[idx] == -2
        if soft.any() and (~soft).any():
            w[soft] = (~soft).sum() / soft.sum()                           # tổng trọng số mẫu mềm = tổng trọng số điểm GT
        pools.append((c, torch.as_tensor(idx, device=dev), torch.as_tensor(w / w.sum(), dtype=torch.float32, device=dev)))
    pc = torch.tensor([a.neg_frac if c < 0 else (1 - a.neg_frac) / (len(pools) - 1) for c, _, _ in pools], device=dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    Zh = torch.as_tensor(Z[ho], dtype=torch.float32, device=dev)
    best, best_state = -1, None
    for step in range(1, a.steps + 1):
        cls = torch.multinomial(pc, a.bs, replacement=True)
        b = torch.cat([pools[k][1][torch.multinomial(pools[k][2], int((cls == k).sum()), replacement=True)]
                       for k in range(len(pools)) if (cls == k).any()])
        loss = soft_loss(head(Zt[b]), y[b], q[b])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            head.eval()
            with torch.no_grad():
                m = evaluate(head(Zh).cpu().numpy(), tab.iloc[ho])
            crit = m["macro_f1"] + np.nan_to_num(m["auc_bg"])
            if crit > best:
                best, best_state = crit, {k: v.detach().clone() for k, v in head.state_dict().items()}
            head.train()
    head.load_state_dict(best_state); head.eval()
    return head


def cmd_heads(a):
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    tab = pd.read_csv(D_DIR / f"{a.save}_table.csv")
    txt = dict(np.load(D_DIR / "text.npz"))
    if bool(txt.get("dummy", False)):
        print("CẢNH BÁO: text.npz là embedding GIẢ (--dummy) — chỉ để chạy thử code")
    RES.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in (a.folds or range(N_FOLDS)):
        d = np.load(D_DIR / f"{a.save}_fold{f}.npz"); Z, L = d["Z"].astype(np.float32), d["L"]
        tr = np.flatnonzero((tab.fold >= 0) & (tab.fold != f)); ho = np.flatnonzero(tab.fold == f); va = np.flatnonzero(tab.fold == -1)
        if a.train_frac < 1:                                               # ít dữ liệu: prior từ chữ có giúp hơn không
            tr = np.random.default_rng(SEED + f).choice(tr, int(len(tr) * a.train_frac), replace=False)
        for kind in a.variants:
            t0 = time.time()
            if kind == "orig":
                lg = {s: L[ix] for s, ix in (("holdout", ho), ("valRIVA", va))}
            else:
                head = train_head(kind, Z, tab, tr, ho, txt, a, dev)
                with torch.no_grad():
                    lg = {s: head(torch.as_tensor(Z[ix], dtype=torch.float32, device=dev)).cpu().numpy() for s, ix in (("holdout", ho), ("valRIVA", va))}
            for split, x in lg.items():
                if len(x):
                    m = evaluate(x, tab.iloc[ho if split == "holdout" else va])
                    rows.append(dict(fold=f, variant=kind, split=split, **m))
            r = rows[-1]
            print(f"fold {f} {kind:7s} | val RIVA: macro-F1 {r['macro_f1']:.4f} AUC nền {r['auc_bg']:.3f} mAP~ {r['mAP_proxy']:.4f}"
                  f" | AP HSIL {r['AP_HSIL']:.3f} ASCH {r['AP_ASCH']:.3f} SCC {r['AP_SCC']:.3f} ASCUS {r['AP_ASCUS']:.3f} ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows)
    tag = f"{a.save}{'_frac' + str(a.train_frac) if a.train_frac < 1 else ''}"
    df.to_csv(RES / f"{tag}_results.csv", index=False, float_format="%.4f")
    cols = ["macro_f1", "auc_bg", "mAP_proxy"] + [f"AP_{c}" for c in CLASSES]
    for split in ("holdout", "valRIVA"):
        s = df[df.split == split].groupby("variant", sort=False)[cols].mean()
        print(f"\n== TRUNG BÌNH {df.fold.nunique()} fold · {split} (mAP~ = trung bình AP xếp hạng 8 lớp trên điểm GT + nền)")
        print(s.round(4).to_string())
    print("->", RES / f"{tag}_results.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("text"); t.add_argument("--dummy", action="store_true", help="embedding ngẫu nhiên (chạy thử khi không có BioMedCLIP)")
    f = sp.add_parser("feats")
    f.add_argument("--save", default="ms_bg"); f.add_argument("--nodes", default="nodes.csv"); f.add_argument("--n_soft", type=int, default=20000)
    f.add_argument("--folds", type=int, nargs="*", default=[]); f.add_argument("--limit_images", type=int, default=0)
    f.add_argument("--bs", type=int, default=64); f.add_argument("--device", default="cuda")
    h = sp.add_parser("heads")
    h.add_argument("--save", default="ms_bg"); h.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    h.add_argument("--folds", type=int, nargs="*", default=[]); h.add_argument("--steps", type=int, default=3000)
    h.add_argument("--bs", type=int, default=512); h.add_argument("--lr", type=float, default=1e-3); h.add_argument("--eval_every", type=int, default=250)
    h.add_argument("--neg_frac", type=float, default=0.25); h.add_argument("--train_frac", type=float, default=1.0)
    h.add_argument("--device", default="cuda")
    a = ap.parse_args()
    {"text": cmd_text, "feats": cmd_feats, "heads": cmd_heads}[a.cmd](a)
