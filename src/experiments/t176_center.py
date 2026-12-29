"""T176: HEAD CHỈNH TÂM có làm tăng mAP của một detector có sẵn không?  Chỉ đổi TÂM của dự đoán; lớp và điểm giữ nguyên.

  crop 224 quanh tâm -> UNI2-h (đóng băng; có thể gộp LoRA của T167) -> 256 patch token (lưới 16 x 16, mỗi ô 14 px)
      -> Linear 1536 -> 256, GELU -> Linear 256 -> 1 -> softmax 256 ô -> vị trí trung bình = (dx, dy) px
  Học : tâm crop = tâm nhãn train + δ (đều trong hình tròn 12 px), đáp án = −δ, loss SmoothL1. Chỉ 2 lớp Linear được học.
  Dùng: tâm mới = tâm detector + (dx, dy), chặn |dời| ≤ 12 px. Một head dùng cho mọi detector.

Lệnh (từ thư mục chứa src/):
  python -u src/experiments/t176_center.py train --out DIR [--lora full_i0.pt]
  python -u src/experiments/t176_center.py apply --out DIR --sub TÊN=results_val.csv [TÊN2=...]      ghi DIR/shift_TÊN.csv (độ dời) rồi chấm
  python -u src/experiments/t176_center.py apply --out DIR --sub TÊN=results_final.csv --write       ảnh final: ghi DIR/TÊN_chinhtam.csv để nộp
"""
import argparse
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ANN_DIR, METRICS_DIR, UNI2_DIR, load_image, slide_of, to_geom   # noqa: E402

MAX_SHIFT, CROP, GRID = 12.0, 224, 16
COLS = ["image_filename", "x", "y", "width", "height", "conf", "class"]


# ---------------------------------------------------------------- 1. UNI2-h đóng băng -> 256 patch token
def load_encoder(dev, lora=""):
    """Dựng khung rỗng (meta) rồi chép từng ma trận từ file lên thẳng GPU -> gần như không tốn RAM."""
    import timm
    dt = torch.bfloat16 if dev.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.device("meta"):
        m = timm.create_model("vit_giant_patch14_224", img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
                              mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked, act_layer=nn.SiLU,
                              reg_tokens=8, dynamic_img_size=True, pretrained=False)
    sd = torch.load(UNI2_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True)
    m.load_state_dict({k: sd[k].to(dev, dt) for k in list(sd)}, strict=True, assign=True); del sd
    left = [n for n, b in m.named_buffers() if b.is_meta]; assert not left, left
    m.extra = torch.zeros(1, 1536)
    if lora:                                                                 # gộp ΔW = 2 · B A của T167 vào phần q và v
        ck = torch.load(lora, map_location="cpu", weights_only=False); L = ck["lora"]; n = 0
        for i, b in enumerate(m.blocks):
            W = b.attn.qkv.weight.data
            for t, s in (("q", 0), ("v", 2 * 1536)):
                A, B = (L[f"blocks.{i}.attn.qkv.lora_{k}.{t}"].float().to(dev) for k in "AB")
                W[s:s + 1536] = (W[s:s + 1536].float() + 2.0 * B @ A).to(W.dtype); n += 1
        m.extra = (ck["v5heads"] if "v5heads" in ck else ck["heads"])["scale"].float()
        print(f"gộp LoRA {lora}: {n} ma trận", flush=True)
    m = m.eval().requires_grad_(False); m.extra = m.extra.to(dev, dt); m.dt = dt
    m.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); m.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    return m


@torch.no_grad()
def patch_tokens(m, x):
    """x (N, 3, 224, 224) trong [0, 1] -> (N, 256, 1536)."""
    t = m._pos_embed(m.patch_embed(((x - m.mean) / m.std).to(m.dt))) + m.extra
    return m.norm(m.blocks(m.norm_pre(t)))[:, 9:].float()                    # bỏ 1 CLS + 8 register


def crops(image, centers):
    """Cắt ô 224 có tâm đúng tại centers (toạ độ hình học), ngoài ảnh tô trắng -> uint8 (N, 3, 224, 224)."""
    H, W = image.shape[:2]; out = np.empty((len(centers), CROP, CROP, 3), np.uint8)
    for i, (cx, cy) in enumerate(centers):
        l, t = cx - CROP / 2, cy - CROP / 2; x0, y0 = math.floor(l), math.floor(t); fx, fy = np.float32(l - x0), np.float32(t - y0)
        R = np.full((CROP + 1, CROP + 1, 3), 255, np.float32); xa, xb, ya, yb = max(0, x0), min(W, x0 + CROP + 1), max(0, y0), min(H, y0 + CROP + 1)
        if xb > xa and yb > ya:
            R[ya - y0:yb - y0, xa - x0:xb - x0] = image[ya:yb, xa:xb]
        top, bot = (1 - fx) * R[:-1, :-1] + fx * R[:-1, 1:], (1 - fx) * R[1:, :-1] + fx * R[1:, 1:]
        out[i] = np.rint((1 - fy) * top + fy * bot)
    return torch.from_numpy(out).permute(0, 3, 1, 2)


# ---------------------------------------------------------------- 2. Head chỉnh tâm
class CenterHead(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.f1, self.f2 = nn.Linear(1536, d), nn.Linear(d, 1)
        nn.init.zeros_(self.f2.weight); nn.init.zeros_(self.f2.bias)         # heatmap đều -> (dx, dy) = (0, 0) lúc đầu
        g = 14.0 * (torch.arange(GRID) - (GRID - 1) / 2); v, u = torch.meshgrid(g, g, indexing="ij")
        self.register_buffer("uv", torch.stack([u.flatten(), v.flatten()], 1))   # tâm từng ô so với giữa crop, px

    def forward(self, tok):
        return self.f2(F.gelu(self.f1(tok))).squeeze(-1).softmax(1) @ self.uv


def turn(x, d, k):
    """Xoay k % 4 lần 90° (ngược kim đồng hồ), k >= 4 thì lật trái phải; vectơ d (dx, dy) đổi theo ảnh."""
    x = torch.rot90(x, k % 4, (-2, -1))
    for _ in range(k % 4):
        d = torch.stack([d[:, 1], -d[:, 0]], 1)
    return (x.flip(-1), d * d.new_tensor([-1.0, 1.0])) if k >= 4 else (x, d)


def disc(rng, n):
    r, t = MAX_SHIFT * np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)
    return np.stack([r * np.cos(t), r * np.sin(t)], 1)


def prefetch(fn, items, workers=4, ahead=8):
    with ThreadPoolExecutor(workers) as ex:
        q, it = [], iter(items)
        for x in it:
            q.append(ex.submit(fn, x))
            if len(q) >= ahead:
                yield q.pop(0).result()
        for f in q:
            yield f.result()


def gt_points(split):
    a = pd.read_csv(ANN_DIR / f"{split}.csv"); a[["x", "y"]] = to_geom(a[["x", "y"]].to_numpy(float)); return a


def report(tag, err0, err1):
    print(f"   {tag}: lệch tâm trung vị {np.median(err0):.2f} -> {np.median(err1):.2f} px | TB {err0.mean():.2f} -> {err1.mean():.2f} | gần hơn ở {np.mean(err1 < err0):.0%} nhân", flush=True)


def train(a, dev):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "head.pt").exists():
        raise SystemExit(f"{out / 'head.pt'} đã có, không ghi đè; đổi --out")
    rng = np.random.default_rng(0); torch.manual_seed(0); g = gt_points("train"); by = {n: d[["x", "y"]].to_numpy() for n, d in g.groupby("image_filename")}
    names = np.array(sorted(by)); wt = np.array([len(by[n]) for n in names], float); wt /= wt.sum()       # nhân nào cũng có cơ hội như nhau
    steps = a.n // 32
    enc = load_encoder(dev, a.lora); head = CenterHead().to(dev); opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    print(f"head {sum(p.numel() for p in head.parameters()):,} tham số | {len(g)} nhân train | {steps} bước x 32 crop | {dev} {enc.dt}", flush=True)

    def item(z):
        n, seed = z; r = np.random.default_rng(seed); p = by[n]; p = p[r.integers(len(p), size=8)]; d = disc(r, 8)
        return crops(load_image(n), p + d), torch.from_numpy(-d).float()
    plan = [(n, int(s)) for n, s in zip(rng.choice(names, steps * 4, p=wt), rng.integers(1 << 31, size=steps * 4))]
    buf, run, t0, s = [], [], time.time(), 0
    for z in prefetch(item, plan):
        buf.append(z)
        if len(buf) < 4:
            continue
        x, d = torch.cat([b[0] for b in buf]).to(dev).float() / 255, torch.cat([b[1] for b in buf]).to(dev); buf = []
        x, d = turn(x, d, int(rng.integers(8))); x = (x * float(rng.uniform(.9, 1.1))).clamp(0, 1)
        loss = F.smooth_l1_loss(head(patch_tokens(enc, x)), d, beta=2.0)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); sched.step(); run.append(loss.item()); s += 1
        if s % 25 == 0 or s == steps:
            e = time.time() - t0; print(f"   bước {s}/{steps} loss {np.mean(run[-25:]):.3f} | {e / 60:.1f} phút, còn ~{e / s * (steps - s) / 60:.1f}", flush=True)
    torch.save(dict(head=head.state_dict(), lora=str(a.lora), n=a.n), out / "head.pt"); print("->", out / "head.pt", flush=True)
    v = gt_points("val").sample(1000, random_state=0).sort_values("image_filename"); d = disc(np.random.default_rng(1), len(v))
    p = predict(enc, head, v.image_filename.to_numpy(), v[["x", "y"]].to_numpy() + d, dev)
    report("kiểm tra trên 1000 nhân VAL, tâm bị dời ngẫu nhiên", np.hypot(*d.T), np.hypot(*(d + p).T))


@torch.no_grad()
def predict(enc, head, names, xy, dev, bs=32, log=False):
    """(dx, dy) cho mỗi tâm hình học xy; chặn độ dài MAX_SHIFT."""
    out = np.zeros((len(xy), 2)); groups = list(pd.Series(names).groupby(names, sort=False).indices.values()); t0 = time.time()
    for k, (rows, x) in enumerate(prefetch(lambda r: (r, crops(load_image(names[r[0]]), xy[r])), groups, 3, 4)):
        for i in range(0, len(rows), bs):
            out[rows[i:i + bs]] = head(patch_tokens(enc, x[i:i + bs].to(dev).float() / 255)).cpu().numpy()
        if log and (k + 1) % 20 == 0:
            e = time.time() - t0; print(f"   {k + 1}/{len(groups)} ảnh | {e / 60:.1f} phút, còn ~{e / (k + 1) * (len(groups) - k - 1) / 60:.1f}", flush=True)
    r = np.hypot(*out.T); return out * np.minimum(1, MAX_SHIFT / np.maximum(r, 1e-9))[:, None]


# ---------------------------------------------------------------- 3. Chấm điểm (mọi khung 100 x 100): mAP50-95 kiểu COCO, đủ nhanh để bootstrap
THR = np.arange(0.5, 1.0, 0.05); REC = np.linspace(0, 1, 101)


def match(sub, gt, box=100.0):
    """{(ảnh, lớp): (conf, tp (n, 10), số nhân)}: ghép tham lam theo điểm, tối đa 100 dòng mỗi ảnh mỗi lớp."""
    S = {k: v[["x", "y", "conf"]].to_numpy(float) for k, v in sub.groupby(["image_filename", "class"])}
    G = {k: v[["x", "y"]].to_numpy(float) for k, v in gt.groupby(["image_filename", "class"])}; res = {}
    for k in set(S) | set(G):
        g = G.get(k, np.zeros((0, 2))); d = S.get(k, np.zeros((0, 3))); d = d[np.argsort(-d[:, 2], kind="stable")[:100]]; tp = np.zeros((len(d), 10), bool)
        if len(g) and len(d):
            o = np.clip(box - np.abs(d[:, None, :2] - g[None]), 0, None).prod(2); iou = o / (2 * box * box - o)
            for j, t in enumerate(THR):
                free = np.ones(len(g), bool)
                for i in np.flatnonzero(iou.max(1) >= t):
                    c = np.where(free, iou[i], -1); b = len(c) - 1 - int(np.argmax(c[::-1]))
                    if c[b] >= t:
                        free[b] = False; tp[i, j] = True
        res[k] = (d[:, 2], tp, len(g))
    return res


def mean_ap(M, images):
    """images có thể lặp (bootstrap). -> (mAP50-95, AP50, AP75)."""
    by = {}
    for (n, c), v in M.items():
        by.setdefault(c, {})[n] = v
    ap = []
    for c, d in by.items():
        L = [d[n] for n in images if n in d]; ng = sum(v[2] for v in L)
        if not ng:
            continue
        s = np.concatenate([v[0] for v in L]); o = np.argsort(-s, kind="stable"); tp = np.concatenate([v[1] for v in L])[o].cumsum(0); r = []
        for j in range(10):
            pr = np.maximum.accumulate((tp[:, j] / np.arange(1, len(tp) + 1))[::-1])[::-1]; i = np.searchsorted(tp[:, j] / ng, REC, side="left")
            r.append(np.where(i < len(pr), pr[np.minimum(i, max(len(pr) - 1, 0))], 0).mean() if len(pr) else 0.0)
        ap.append(r)
    m = np.mean(ap, 0); return m.mean(), m[0], m[5]


def dedup(sub, r=8.0):
    """Trong cùng ảnh, cùng lớp: hai dòng cách nhau <= r px thì giữ dòng điểm cao hơn."""
    keep = np.ones(len(sub), bool); xy, cf = sub[["x", "y"]].to_numpy(float), sub.conf.to_numpy()
    for rows in sub.groupby(["image_filename", "class"]).indices.values():
        o = rows[np.argsort(-cf[rows], kind="stable")]; nb = cKDTree(xy[o]).query_ball_point(xy[o], r)
        for i in range(len(o)):
            if keep[o[i]]:
                keep[o[[j for j in nb[i] if j > i]]] = False
    return sub[keep]


def official(sub, gt):
    for p in (METRICS_DIR.parent, METRICS_DIR):
        sys.path.insert(0, str(p))
    try:
        from riva_metrics import RIVA3C_Tester as T
    except ImportError:
        from riva3c_tester import RIVA3C_Tester as T
    return float(T.compute_mAP(sub[COLS], gt)["map"])


def apply(a, dev):
    out = Path(a.out); enc = head = None; val_gt = pd.read_csv(ANN_DIR / "val.csv")
    for spec in a.sub:
        tag, f = spec.split("=", 1); sub = pd.read_csv(f); print(f"\n=== {tag}: {f}", flush=True)
        if "conf" not in sub:                                                # file chỉ có tâm + điểm (không có lớp), toạ độ hình học
            sub = sub.rename(columns={"det_score": "conf", "score": "conf"}); sub[["x", "y"]] -= to_geom(np.zeros((1, 2)))[0]; sub["class"] = 0; sub["width"] = sub["height"] = 100.0
        if not a.write:
            sub = sub[sub.image_filename.isin(set(val_gt.image_filename))].reset_index(drop=True)
        node = sub.groupby(["image_filename", "x", "y"], as_index=False).conf.max()
        node = node.sort_values(["image_filename", "conf"], ascending=[True, False]).groupby("image_filename").head(a.top).reset_index(drop=True); sf = out / f"shift_{tag}.csv"
        if sf.exists():
            node = pd.read_csv(sf, float_precision="round_trip"); print(f"   đọc lại {sf}", flush=True)
        else:
            if enc is None:
                ck = torch.load(out / "head.pt", map_location="cpu", weights_only=False); enc = load_encoder(dev, ck["lora"]); head = CenterHead().to(dev); head.load_state_dict(ck["head"])
            print(f"   {len(node)} tâm (tối đa {a.top} tâm điểm cao nhất mỗi ảnh)", flush=True)
            node[["dx", "dy"]] = predict(enc, head, node.image_filename.to_numpy(), to_geom(node[["x", "y"]].to_numpy(float)), dev, log=True); node.to_csv(sf, index=False)
        d = sub[["image_filename", "x", "y"]].merge(node[["image_filename", "x", "y", "dx", "dy"]], how="left", on=["image_filename", "x", "y"])[["dx", "dy"]].fillna(0).to_numpy()
        move = lambda k: sub.assign(x=sub.x + k * d[:, 0], y=sub.y + k * d[:, 1])
        if a.write:
            dst = out / f"{tag}_chinhtam.csv"; w = dedup(move(1.0)); w = w[COLS].reset_index(drop=True); w.insert(0, "id", np.arange(len(w)))
            w.to_csv(dst, index=False); print(f"   -> {dst} ({w.image_filename.nunique()} ảnh, {len(w)} dòng, từ {len(sub)})", flush=True); continue
        gt = val_gt[val_gt.image_filename.isin(set(sub.image_filename))][COLS[:5] + ["class"]].copy()
        if sub["class"].nunique() == 1:
            gt["class"] = 0; print("   file không có lớp -> chấm riêng phần PHÁT HIỆN (coi mọi nhân là một lớp)", flush=True)
        e0, e1 = [], []; best = node.sort_values("conf", ascending=False)
        for n, q in best.groupby("image_filename"):                          # với mỗi nhân: tâm điểm cao nhất trong 15 px
            T = cKDTree(q[["x", "y"]].to_numpy())
            for p in gt[gt.image_filename == n][["x", "y"]].to_numpy(float):
                i = T.query_ball_point(p, 15)
                if i:
                    r = q.iloc[min(i)]; e0.append(np.hypot(r.x - p[0], r.y - p[1])); e1.append(np.hypot(r.x + r.dx - p[0], r.y + r.dy - p[1]))
        report(f"tâm của {tag} trên {len(e0)} nhân val", np.array(e0), np.array(e1))
        base = dedup(sub); V = {"gốc": sub, "gốc + gộp trùng 8 px": base, "CHỈNH TÂM + gộp trùng": dedup(move(1.0)), "chỉnh nửa độ dời + gộp trùng": dedup(move(0.5))}
        imgs = sorted(gt.image_filename.unique()); sl = pd.Series(imgs).groupby([slide_of(n) for n in imgs]).apply(list).tolist(); rng = np.random.default_rng(0)
        R = [sum((sl[k] for k in rng.integers(len(sl), size=len(sl))), []) for _ in range(a.nboot)]; bb = None
        for name, s in V.items():
            M = match(s, gt); m = mean_ap(M, imgs); line = f"   {name:<30} mAP {m[0]:.4f} | AP50 {m[1]:.4f} | AP75 {m[2]:.4f}"
            if name.startswith("gốc +"):
                b0, bb = m[0], np.array([mean_ap(M, r)[0] for r in R])
            elif bb is not None:
                D = np.array([mean_ap(M, r)[0] for r in R]) - bb; line += f" | so gốc + gộp {m[0] - b0:+.4f} KTC95 theo slide [{np.percentile(D, 2.5):+.4f}, {np.percentile(D, 97.5):+.4f}], hơn {np.mean(D > 0):.0%}"
            print(line, flush=True)
        if a.official:
            try:
                print("   bộ chấm chính thức: " + " | ".join(f"{n} {official(V[n], gt):.4f}" for n in ("gốc", "CHỈNH TÂM + gộp trùng")), flush=True)
            except ImportError as e:
                print(f"   (bỏ qua bộ chấm chính thức: {e})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train"); t.add_argument("--out", required=True); t.add_argument("--lora", default=""); t.add_argument("--n", type=int, default=24000, help="tổng số crop học"); t.add_argument("--lr", type=float, default=5e-3)
    p = sp.add_parser("apply"); p.add_argument("--out", required=True); p.add_argument("--sub", nargs="+", required=True); p.add_argument("--top", type=int, default=100)
    p.add_argument("--write", action="store_true"); p.add_argument("--official", action="store_true"); p.add_argument("--nboot", type=int, default=200)
    a = ap.parse_args(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (train if a.cmd == "train" else apply)(a, dev); print("=== DONE t176", a.cmd, flush=True)
