"""TẦNG 2 + 3 HUẤN LUYỆN ĐẦU CUỐI · UNI2-h + LoRA (rank r trên query, value của mọi khối attention) học CHUNG với FusionNet (t31).
Thay cho "UNI2-h đóng băng + token cache" của t21 / t32: cùng 3 crop 64 / 128 / 256 trên ảnh gốc, cùng to224, cùng FusionNet,
chỉ khác là gradient của loss phân loại đi ngược về bộ mã hoá qua các ma trận LoRA (UNI2-h gốc vẫn đóng băng).
- Khởi tạo: FusionNet fold f lấy từ tầng 3 của v3 (<RIVA3_WORK>/<--init_st3>/fold{f}.pt, đã train trên đúng các fold != f),
  LoRA có B = 0 -> ở bước 0 mô hình TRÙNG v3 (dòng "bước 0" trong log = mốc so sánh của chính fold đó).
- 5 fold theo slide như t32: fold f train trên ảnh train thuộc fold != f, chọn bước có macro-F1 cao nhất trên fold f (kể cả bước 0).
- Dữ liệu train giống t21: tế bào có nhãn + detection không nhãn (lớp 9, nếu tầng 3 có lớp 9), lấy mẫu cân bằng theo lớp;
  augment = 1 trong 8 phép lật / xoay (chính xác quanh tâm), như các biến thể của t21. BatchNorm của ResNet-18 giữ cố định (batch nhỏ).
- Bộ nhớ: micro-batch --bs tế bào (x 3 crop qua ViT-H), cộng dồn gradient --accum, gradient checkpointing từng khối ViT.
- --predict: ghi node_feats mới (<--out>) cho tầng 4: copy từ <--src> (mặc định RIVA3_NF) rồi THAY logit / ord / plab bằng mô hình đầu cuối;
  ảnh train fold f dùng mô hình fold f (OOF), ảnh val / test dùng trung bình xác suất 5 mô hình. CLS, hình thái giữ nguyên.

Chạy:  python -u src/stage2/t34_e2e_lora.py --steps 2000                  # train 5 fold -> <RIVA3_WORK>/stage3_e2e/fold{f}.pt
       python -u src/stage2/t34_e2e_lora.py --predict --variants 0       # -> <RIVA3_WORK>/node_feats_e2e
       RIVA3_NF=node_feats_e2e python -u src/riva_pipeline_3/t42_graph.py --model C --seed 0 --no_lora_feat --name E_s0
Thử nhỏ:  --backbone tiny --device cpu --folds 0 --steps 4 --bs 2 --accum 1 --eval_every 2 --limit_val 16
"""
from functools import lru_cache
import argparse
import json
import math
import os
import time

# THƯ VIỆN
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from tqdm import tqdm

from config import WORK, OUT, N_FOLDS, SEED, BG_ID, CLASSES, load_image
from features import load_backbone, crops_224, encode_tokens, tokens_for
from t31_fusion import FusionNet, focal_ordinal_loss, class_weights, macro_f1, N_CLS
from t32_stage3 import labeled_f1
from t33_node_feats import stage3_probs



# KHỐI 1. LoRA: thêm 2 ma trận nhỏ bên cạnh lớp attention; chỉ học phần thêm này,
# UNI2-h gốc giữ nguyên.
# ---------------- LoRA cho attn.qkv gộp của timm ----------------
class LoRAQKV(nn.Module):
    """qkv đóng băng + ΔW = B·A (rank r) chỉ cộng vào lát query [0:d] và value [2d:3d]; B = 0 lúc đầu -> trùng mô hình gốc."""

    def __init__(self, base, r=2, alpha=None):
        super().__init__()
        self.base, self.d, self.scale = base, base.in_features, (alpha or 2 * r) / r
        self.lora_A = nn.ParameterDict({t: nn.Parameter(nn.init.kaiming_uniform_(torch.empty(r, self.d), a=math.sqrt(5))) for t in "qv"})
        self.lora_B = nn.ParameterDict({t: nn.Parameter(torch.zeros(self.d, r)) for t in "qv"})

    def forward(self, x):
        out = self.base(x); d = self.d
        dq, dv = ((x @ self.lora_A[t].to(x.dtype).t()) @ self.lora_B[t].to(x.dtype).t() * self.scale for t in "qv")
        return torch.cat([out[..., :d] + dq.to(out.dtype), out[..., d:2 * d], out[..., 2 * d:] + dv.to(out.dtype)], -1)


# Đánh đổi tốc độ lấy bộ nhớ: không lưu kết quả trung gian, khi cần thì tính lại.
class CkptBlock(nn.Module):
    """Gradient checkpointing cho 1 khối ViT (không lưu activation, tính lại khi backward)."""

    def __init__(self, blk):
        super().__init__()
        self.blk = blk

    def forward(self, x, *args, **kw):
        if torch.is_grad_enabled():
            return checkpoint(self.blk, x, *args, use_reentrant=False, **kw)
        return self.blk(x, *args, **kw)


# Chọn kiểu số 16 bit phù hợp với GPU.
def _amp_dtype():
    """bf16 trên GPU Ampere trở lên (RTX 30xx/40xx/50xx, A100); fp16 trên GPU cũ không có bf16 phần cứng (T4, P100 của Kaggle).
    Ép bằng biến môi trường RIVA_AMP=fp32|fp16|bf16 (fp32 = tắt autocast, chậm hơn nhưng không tràn số)."""
    import os
    forced = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}.get(os.environ.get("RIVA_AMP", "").lower())
    if forced is not None:
        return forced
    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16


AMP_DT = _amp_dtype()


# Gắn LoRA vào mọi khối của UNI2-h và khoá toàn bộ phần còn lại.
def lora_backbone(name, dev, r, ckpt=True):
    m = load_backbone(name, str(dev))
    if dev.type == "cuda":
        m = m.to(AMP_DT)                                                  # bf16 (ổn định hơn) nếu GPU hỗ trợ, ngược lại fp16
    for blk in m.blocks:
        blk.attn.qkv = LoRAQKV(blk.attn.qkv, r)
    for p in m.parameters():
        p.requires_grad = False
    for n, p in m.named_parameters():
        if "lora_" in n:
            p.data = p.data.float(); p.requires_grad = True
    if ckpt:
        m.blocks = nn.Sequential(*[CkptBlock(b) for b in m.blocks])
    return m.to(dev).eval()


# KHỐI 2. Lưu và nạp riêng trọng số LoRA (file rất nhỏ).
def _key(n):
    return n.replace(".blk.", ".")                                        # tên không phụ thuộc có CkptBlock hay không


def lora_state(m):
    return {_key(n): p.detach().cpu().clone() for n, p in m.named_parameters() if "lora_" in n}


def reset_lora(m, state=None):
    """state=None: A ngẫu nhiên, B = 0 (= UNI2-h gốc); ngược lại nạp trọng số LoRA đã lưu."""
    g = torch.Generator().manual_seed(SEED)
    for n, p in m.named_parameters():
        if "lora_" in n:
            if state is not None:
                p.data.copy_(state[_key(n)])
            elif "lora_B" in n:
                p.data.zero_()
            else:
                p.data.copy_(nn.init.kaiming_uniform_(torch.empty(p.shape), a=math.sqrt(5), generator=g))


# KHỐI 3. DỮ LIỆU: đọc ảnh gốc (giữ lại vài ảnh gần nhất cho đỡ đọc lại).
# ---------------- dữ liệu ----------------
@lru_cache(maxsize=16)
def raw_image(name):
    return load_image(name)


# Bảng mẫu train: nhân có nhãn cộng thêm một số điểm nền.
def train_table(nodes, use_bg, bg_ratio):
    """Như t21: tế bào có nhãn (train / val) + detection không nhãn lấy mẫu theo det_score làm lớp 9."""
    lab = nodes[(nodes.y_label >= 0) & nodes.split.isin(["train", "val"])].copy()
    if use_bg and bg_ratio > 0:
        pool = nodes[(nodes.y_label < 0) & (nodes.source == "det") & nodes.image_filename.isin(set(lab.image_filename))]
        n_bg = min(len(pool), int(round(bg_ratio * len(lab))))
        w = pool.det_score.clip(lower=1e-4).to_numpy(); w = w / w.sum()
        bg = pool.iloc[np.random.default_rng(SEED).choice(len(pool), n_bg, replace=False, p=w)].copy(); bg["y_label"] = BG_ID
        lab = pd.concat([lab, bg], ignore_index=True)
    return lab.rename(columns={"y_label": "label"}).reset_index(drop=True)


# Một mẫu = các vùng cắt quanh một nhân, lật/xoay ngẫu nhiên khi train.
class CellSet(torch.utils.data.Dataset):
    def __init__(self, tab, train):
        self.names, self.xy = tab.image_filename.to_numpy(), tab[["x", "y"]].to_numpy(np.float64)
        self.y, self.train = tab.label.to_numpy(np.int64), train

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        v = int(np.random.randint(8)) if self.train else 0
        cr, raw = crops_224(raw_image(self.names[i]), self.xy[i:i + 1], v, "cpu")
        return [t[0] for c in sorted(cr) for t in cr[c]] + [torch.from_numpy(raw[0]), self.y[i]]   # cỡ 64, 128, 256


# Lấy mẫu đều giữa các lớp, để lớp hiếm không bị bỏ quên.
class BalancedSampler(torch.utils.data.Sampler):
    """Mỗi mẫu: chọn lớp đều, rồi chọn tế bào trong lớp (có hoàn lại) — như --n_per_class của t32."""

    def __init__(self, y, n, seed):
        self.by = [np.flatnonzero(y == c) for c in np.unique(y)]; self.n, self.rng = n, np.random.default_rng(seed)

    def __len__(self):
        return self.n

    def __iter__(self):
        for c in self.rng.integers(len(self.by), size=self.n):
            yield int(self.rng.choice(self.by[c]))


# KHỐI 4. Chạy xuôi: cắt ảnh -> UNI2-h -> mạng hợp nhất.
def forward(bb, net, batch, dev):
    x_n, v_n, x_c, v_c, x_x, v_x, raw, y = [t.to(dev, non_blocking=True) for t in batch]
    B = len(y)
    cls, tok, tv = encode_tokens(bb, torch.cat([x_n, x_c, x_x]), torch.cat([v_n, v_c, v_x]))   # 1 lượt ViT cho cả 3 cỡ
    _, lg, od = net(tok[:B], tv[:B], tok[B:2 * B], tv[B:2 * B], tok[2 * B:], tv[2 * B:], raw)
    return lg, od, y


# Chấm F1 trên tập giữ lại.
@torch.no_grad()
def evaluate(bb, net, loader, dev, n_out):
    net.eval(); L, Y = [], []
    for batch in loader:
        with torch.autocast(dev.type, dtype=AMP_DT, enabled=dev.type == "cuda" and AMP_DT != torch.float32):
            lg, _, y = forward(bb, net, batch, dev)
        L.append(lg.float().cpu().numpy()); Y.append(y.cpu().numpy())
    L, Y = np.concatenate(L), np.concatenate(Y)
    return macro_f1(Y, L.argmax(1)), labeled_f1(Y, L)


# Giữ nguyên thống kê BatchNorm (batch quá nhỏ).
def freeze_bn(net):
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


# Khởi tạo mạng hợp nhất từ bản trước.
def load_init(f, a, D, dev):
    p = WORK / a.init_st3 / f"fold{f}.pt"
    if p.exists():
        ck = torch.load(p, map_location="cpu", weights_only=False)
        net = FusionNet(ck["D"], d=ck["d"], layers=ck["layers"], grid=ck["grid"], pretrained_cnn=False, n_out=ck.get("n_out", N_CLS),
                            drop_src=ck.get("drop_src", ()))
        net.load_state_dict(ck["state"]); cfg = dict(D=ck["D"], d=ck["d"], layers=ck["layers"], grid=ck["grid"], n_out=ck.get("n_out", N_CLS))
    else:
        print(f"CẢNH BÁO: không có {p} -> FusionNet khởi tạo ngẫu nhiên (chỉ dùng để chạy thử)")
        cfg = dict(D=D, d=64, layers=2, grid=7, n_out=N_CLS + 1); net = FusionNet(**{k: cfg[k] for k in ("D", "d", "layers", "grid", "n_out")}, pretrained_cnn=False)
    return net.to(dev), cfg


# KHỐI 5. HUẤN LUYỆN 5 fold (bản v4; bản cuối chỉ mượn phần LoRA ở trên).
def train(a, dev):
    nodes = pd.read_csv(WORK / a.nodes)
    bb = lora_backbone(a.backbone, dev, a.rank, not a.no_ckpt)
    out = WORK / a.save; out.mkdir(parents=True, exist_ok=True)
    rep = []
    for f in (a.folds or range(N_FOLDS)):
        net, cfg = load_init(f, a, bb.num_features, dev)
        tab = train_table(nodes, cfg["n_out"] > N_CLS, a.bg_ratio)
        tr, va = tab[(tab.fold >= 0) & (tab.fold != f)], tab[tab.fold == f]
        if a.limit_images:                                                # chạy thử: chỉ vài ảnh
            tr = tr[tr.image_filename.isin(sorted(set(tr.image_filename))[:a.limit_images])]
            va = va[va.image_filename.isin(sorted(set(va.image_filename))[:a.limit_images])]
        if a.limit_val:
            va = va.sample(min(len(va), a.limit_val), random_state=SEED)
        reset_lora(bb)
        cw = class_weights(tr.label.to_numpy(), a.class_weight_pow, cfg["n_out"]).to(dev)
        mk = lambda ds, **kw: torch.utils.data.DataLoader(ds, num_workers=a.workers, pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0, **kw)
        tl = mk(CellSet(tr, True), batch_size=a.bs, sampler=BalancedSampler(tr.label.to_numpy(), a.steps * a.accum * a.bs, SEED + f), drop_last=True)
        vl = mk(CellSet(va, False), batch_size=a.eval_bs)
        groups = [dict(params=[p for p in bb.parameters() if p.requires_grad], lr=a.lr_lora, weight_decay=1e-4),
                  dict(params=list(net.parameters()), lr=a.lr_fusion, weight_decay=0.05)]
        opt = torch.optim.AdamW(groups)
        warm = max(1, int(0.1 * a.steps))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, a.steps - warm))))
        f1, f8 = evaluate(bb, net, vl, dev, cfg["n_out"])
        print(f"fold {f} bước 0 (= v3, LoRA = 0): macro-F1 {f1:.3f} | macro-F1 8 nhãn {f8:.3f}")
        hist = [dict(fold=f, step=0, macro_f1=f1, macro_f1_8=f8)]
        best, best_state = f1, (lora_state(bb), {k: v.cpu().clone() for k, v in net.state_dict().items()}, 0)
        net.train(); freeze_bn(net); opt.zero_grad(set_to_none=True)
        step, run, t0 = 0, 0.0, time.time()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for i, batch in enumerate(tl, 1):
            with torch.autocast(dev.type, dtype=AMP_DT, enabled=dev.type == "cuda" and AMP_DT != torch.float32):
                lg, od, y = forward(bb, net, batch, dev)
            loss = focal_ordinal_loss(lg, od, y, cw, ord_w=a.ord_w) / a.accum
            loss.backward(); run += loss.item()
            if i % a.accum:
                continue
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % a.eval_every == 0 or step == a.steps:
                f1, f8 = evaluate(bb, net, vl, dev, cfg["n_out"])
                mem = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0
                print(f"fold {f} bước {step}/{a.steps} loss {run / a.eval_every:.3f} | macro-F1 {f1:.3f} | macro-F1 8 nhãn {f8:.3f} "
                      f"| VRAM đỉnh {mem:.1f} GB ({time.time() - t0:.0f}s)")
                hist.append(dict(fold=f, step=step, macro_f1=f1, macro_f1_8=f8)); run = 0.0
                if f1 > best:
                    best, best_state = f1, (lora_state(bb), {k: v.cpu().clone() for k, v in net.state_dict().items()}, step)
                net.train(); freeze_bn(net)
        torch.save(dict(lora=best_state[0], state=best_state[1], step=best_state[2], macro_f1=best, rank=a.rank, **cfg), out / f"fold{f}.pt")
        print(f"-> fold {f}: chọn bước {best_state[2]} (macro-F1 {best:.3f}; bước 0 = {hist[0]['macro_f1']:.3f})")
        rep += hist
    d = OUT / "t34_e2e"; d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rep).to_csv(d / f"history_{a.save}_folds{''.join(map(str, a.folds)) or 'all'}.csv", index=False); print("->", out)


# KHỐI 6. Dự đoán và lưu đặc trưng cho tầng sau.
@torch.no_grad()
def predict(a, dev):
    src, dst = WORK / a.src, WORK / a.out
    n_src = len(list(src.glob("*.npz")))
    assert src != dst, f"--src và --out trùng nhau ({src})"
    assert n_src, f"không có node_feats nguồn trong {src} (đặt --src, ví dụ node_feats)"
    print(f"nguồn {src} ({n_src} ảnh) -> {dst}")
    dst.mkdir(parents=True, exist_ok=True)
    files = [p for p in sorted(src.glob("*.npz")) if not (dst / p.name).exists()]
    fold_of = {p: int(np.load(p)["fold"]) for p in files}
    bb = lora_backbone(a.backbone, dev, a.rank, ckpt=False)
    acc = {}                                                               # val / test: tổng (P8, ord, plab) qua các fold

    def run(p, f, net):
        z = np.load(p); vs = list(z["variants"]) if a.variants is None else a.variants
        if len(z["xy"]) == 0:
            e = np.zeros((0, len(vs)), np.float32)
            return vs, [np.zeros((0, len(vs), N_CLS), np.float32), e, e]
        img = raw_image(p.name[:-4]); res = []
        for v in vs:
            t = tokens_for(bb, img, z["xy"], v, str(dev), a.eval_bs)
            lg, od, pl = stage3_probs({f: net}, t, f, dev)
            res.append((np.exp(lg), od, pl))
        return vs, [np.stack(x, 1) for x in zip(*res)]

    def save(p, vs, P8, O, PL):
        z = dict(np.load(p)); keep = [list(z["variants"]).index(v) for v in vs]
        z["cls"] = z["cls"][:, keep]; z["variants"] = np.array(vs)
        z.update(logit=np.log(P8 + 1e-8).astype(np.float32), ord=O.astype(np.float32), plab=PL.astype(np.float32))
        np.savez(dst / p.name, **z)

    folds = a.folds or list(range(N_FOLDS))
    for f in folds:
        ck = torch.load(WORK / a.save / f"fold{f}.pt", map_location="cpu", weights_only=False)
        reset_lora(bb, ck["lora"])
        net = FusionNet(ck["D"], d=ck["d"], layers=ck["layers"], grid=ck["grid"], pretrained_cnn=False, n_out=ck["n_out"],
                        drop_src=ck.get("drop_src", ()))
        net.load_state_dict(ck["state"]); net = net.to(dev).eval()
        for p in tqdm([p for p in files if fold_of[p] == f or fold_of[p] < 0], desc=f"fold {f}"):
            vs, (P8, O, PL) = run(p, f, net)
            if fold_of[p] == f:
                save(p, vs, P8, O, PL)
            else:
                s = acc.get(p)
                acc[p] = (vs, [P8, O, PL]) if s is None else (vs, [x + y for x, y in zip(s[1], [P8, O, PL])])
    for p, (vs, s) in acc.items():
        save(p, vs, *[x / len(folds) for x in s])
    print(f"-> {dst} ({len(files)} ảnh)")


# Đọc tham số dòng lệnh.
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", default="nodes.csv"); ap.add_argument("--backbone", default="uni2-h"); ap.add_argument("--device", default="cuda")
    ap.add_argument("--init_st3", default=os.environ.get("RIVA3_ST3", "stage3"), help="tầng 3 của v3 để khởi tạo FusionNet")
    ap.add_argument("--save", default="stage3_e2e"); ap.add_argument("--rank", type=int, default=2)
    ap.add_argument("--steps", type=int, default=2000, help="số lần cập nhật trọng số (mỗi lần = bs x accum tế bào)")
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--accum", type=int, default=4); ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_bs", type=int, default=64); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lr_lora", type=float, default=3e-4); ap.add_argument("--lr_fusion", type=float, default=5e-5)
    ap.add_argument("--ord_w", type=float, default=0.5); ap.add_argument("--class_weight_pow", type=float, default=0.5)
    ap.add_argument("--bg_ratio", type=float, default=1.0); ap.add_argument("--folds", type=int, nargs="*", default=[])
    ap.add_argument("--limit_val", type=int, default=0); ap.add_argument("--limit_images", type=int, default=0)
    ap.add_argument("--no_ckpt", action="store_true", help="tắt gradient checkpointing")
    ap.add_argument("--predict", action="store_true"); ap.add_argument("--out", default="node_feats_e2e")
    ap.add_argument("--src", default=os.environ.get("RIVA3_NF", "node_feats"), help="node_feats nguồn (CLS, hình thái, toạ độ nút) khi --predict")
    ap.add_argument("--variants", type=int, nargs="+", default=None, help="biến thể lật / xoay khi --predict (mặc định: như node_feats nguồn)")
    a = ap.parse_args()
    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    predict(a, dev) if a.predict else train(a, dev)
