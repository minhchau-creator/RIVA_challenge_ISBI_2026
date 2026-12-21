"""T136 CNN NHỎ CHỈNH TÂM detection (thay "MeanHead" trên feature neck của Center-DETR / đội Yan Kong) — chạy CPU.
Lý do (an_center_err 2026-12-04, val): lệch tâm trung vị top1 4.37 px, Kong 4.35, RT-DETR (học thẳng điểm) 2.86 -> tâm click HỌC ĐƯỢC;
oracle tâm top1 .2378 -> .3077. Đặc trưng thủ công (T135) không đoán được (R² < 0).
Học: CHỈ GT train. Mỗi GT -> điểm p = g + nhiễu (Gauss σ, cắt ≤ 12 px) -> crop RGB crop×crop quanh p -> CNN hồi quy (g − p). Lật / xoay 90° (đổi dấu đích theo).
Dự đoán: mỗi nút val / test / final, TTA 8 phép đối xứng, lặp --iters lần; giới hạn tổng độ dời --max_shift.
Đo trên val (detector top1 sạch, CNN chưa thấy val): |d| trước / sau trên nút trúng GT.
Ghi stage4/pred_<pred>_cnn.csv và pred_<pred>_cnn50.csv (một nửa độ dời) cho mỗi --pred.
Chạy:  python -u src/stage3/t136_center_cnn.py --pred MS_bgT1_t90_flat_allR_lgbmT1_mean MS_bgT1_t90_flat_allR_lgbmT1_mean_objg
"""
# THƯ VIỆN (mạng CNN nhỏ chỉnh tâm, thí nghiệm)
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import WORK, ANN_DIR, image_path, to_geom, to_label   # noqa: E402
from t134_objectness import match, img_file   # noqa: E402


# Đọc ảnh.
def load(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


# Cắt vùng quanh mỗi tâm.
def crops(img, xy, c):
    """Crop c×c tâm tại round(xy) (đệm phản xạ). Trả (n, 3, c, c) float và phần lẻ (xy − tâm nguyên)."""
    h = c // 2; pad = np.pad(img, ((h + 2, h + 2), (h + 2, h + 2), (0, 0)), mode="reflect"); ij = np.rint(xy).astype(int)
    out = np.stack([pad[y + 2:y + 2 + c, x + 2:x + 2 + c] for x, y in ij]) if len(ij) else np.zeros((0, c, c, 3), np.uint8)
    return out.transpose(0, 3, 1, 2), xy - ij


# Mạng CNN nhỏ.
class Net(nn.Module):
    def __init__(self, c):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))
        self.f = nn.Sequential(blk(3, 24), nn.MaxPool2d(2), blk(24, 48), nn.MaxPool2d(2), blk(48, 96), nn.MaxPool2d(2), blk(96, 128))
        self.h = nn.Sequential(nn.Flatten(), nn.Linear(128 * (c // 8) ** 2, 256), nn.ReLU(True), nn.Dropout(0.2), nn.Linear(256, 2))

    def forward(self, x):
        return self.h(self.f(x))


# Phương án dùng ResNet18.
class R18(nn.Module):
    """ResNet18 ImageNet (conv1..layer3, giữ bản đồ không gian) -> MLP hồi quy (dx, dy). crop 65 -> 256 x 5 x 5."""
    def __init__(self, c):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet18(weights="IMAGENET1K_V1")
        self.f = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
        with torch.no_grad():
            n = self.f(torch.zeros(1, 3, c, c)).numel()
        self.h = nn.Sequential(nn.Flatten(), nn.Linear(n, 256), nn.ReLU(True), nn.Dropout(0.2), nn.Linear(256, 2))

    def forward(self, x):
        return self.h(self.f(x))


ARCH = "small"
MEAN = {"small": (0.7, 0.7, 0.7), "r18": (0.485, 0.456, 0.406)}; STD = {"small": (0.2, 0.2, 0.2), "r18": (0.229, 0.224, 0.225)}


# Chọn kiến trúc.
def make_net(a):
    return R18(a.crop) if a.arch == "r18" else Net(a.crop)


# Chuẩn hoá ảnh.
def norm(x):
    m = torch.tensor(MEAN[ARCH]).view(1, 3, 1, 1); sd = torch.tensor(STD[ARCH]).view(1, 3, 1, 1)
    return (torch.as_tensor(x, dtype=torch.float32) / 255.0 - m) / sd


SYM = [(k, f) for k in range(4) for f in (False, True)]                       # 8 phép đối xứng của hình vuông


# Lật, xoay ảnh và đổi đích tương ứng.
def apply_sym(x, t, k, f):
    """x (n,3,c,c) tensor; t (n,2) đích (dx, dy) theo trục ảnh (x = cột, y = hàng). Lật ngang rồi xoay k·90° (ngược kim đồng hồ trong mảng)."""
    if f:
        x = x.flip(-1); t = t * torch.tensor([-1.0, 1.0])
    for _ in range(k):
        x = torch.rot90(x, 1, (-2, -1)); t = torch.stack([t[:, 1], -t[:, 0]], 1)   # rot90 (hàng, cột): điểm (dx, dy) -> (dy, −dx)
    return x, t


# Đổi dự đoán về hướng gốc.
def inv_sym(t, k, f):
    for _ in range(k):
        t = torch.stack([-t[:, 1], t[:, 0]], 1)
    if f:
        t = t * torch.tensor([-1.0, 1.0])
    return t


# Train trước trên nhãn train.
def train(a):
    gt = pd.read_csv(ANN_DIR / "train.csv"); names = sorted(gt.image_filename.unique()); t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        imgs = dict(zip(names, ex.map(lambda n: load(image_path(n)), names)))
    G = {n: to_geom(g[["x", "y"]].to_numpy(float)) for n, g in gt.groupby("image_filename")}
    print(f"train: {len(names)} ảnh, {len(gt)} GT ({time.time() - t0:.0f}s nạp ảnh)", flush=True)
    rng = np.random.default_rng(0); torch.manual_seed(0); net = make_net(a); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(gt) * a.rep // a.bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps); s = 0
    for ep in range(a.epochs):
        X, T = [], []
        for n in names:
            g = np.repeat(G[n], a.rep, 0); e = rng.normal(0, a.sigma, g.shape); e *= np.minimum(1, 12 / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-6))
            p = np.clip(g + e, 0, 1023); c, fr = crops(imgs[n], p, a.crop); X.append(c); T.append(g - p + fr)   # đích tính từ tâm crop nguyên
        X = np.concatenate(X); T = np.concatenate(T).astype(np.float32); o = rng.permutation(len(X)); net.train(); L = []
        for i in range(0, len(o) - a.bs + 1, a.bs):
            b = o[i:i + a.bs]; x, t = norm(X[b]), torch.as_tensor(T[b]); k, f = SYM[rng.integers(8)]; x, t = apply_sym(x, t, k, f)
            x = x * (1 + 0.1 * torch.randn(len(b), 3, 1, 1)) + 0.1 * torch.randn(len(b), 3, 1, 1)   # lệch màu nhẹ
            loss = nn.functional.smooth_l1_loss(net(x), t, beta=1.0); opt.zero_grad(); loss.backward(); opt.step(); sch.step(); s += 1; L.append(loss.item())
            if s % 200 == 0:
                print(f"   ep {ep + 1}/{a.epochs} bước {s}/{steps} loss {np.mean(L[-200:]):.3f}  ({time.time() - t0:.0f}s)", flush=True)
        print(f"ep {ep + 1}: loss {np.mean(L):.3f}", flush=True)
    return net


# Train thêm trên độ lệch thật của detector.
def finetune(net0, a, samples, rng):
    """samples: list (ảnh, xy nút hình học, g tâm GT hình học). Học thêm trên độ lệch thật của detector (+ rung nhẹ σ 1.5 px), 8 đối xứng."""
    import copy
    net = copy.deepcopy(net0); opt = torch.optim.AdamW(net.parameters(), lr=a.ft_lr, weight_decay=1e-4); net.train()
    for ep in range(a.ft_epochs):
        X, T = [], []
        for img, xy, g in samples:
            xr = np.repeat(xy, a.rep, 0); gr = np.repeat(g, a.rep, 0); p = np.clip(xr + rng.normal(0, 1.5, xr.shape), 0, 1023)
            c, fr = crops(img, p, a.crop); X.append(c); T.append(gr - p + fr)
        X = np.concatenate(X); T = np.concatenate(T).astype(np.float32); o = rng.permutation(len(X))
        for i in range(0, len(o), a.bs):
            b = o[i:i + a.bs]; x, t = norm(X[b]), torch.as_tensor(T[b]); k, f = SYM[rng.integers(8)]; x, t = apply_sym(x, t, k, f)
            loss = nn.functional.smooth_l1_loss(net(x), t, beta=1.0); opt.zero_grad(); loss.backward(); opt.step()
    return net


# Dự đoán độ lệch (trung bình 8 hướng).
@torch.no_grad()
def predict(net, a, img, xy):
    net.eval(); tot = np.zeros_like(xy)
    for _ in range(a.iters):
        c, fr = crops(img, np.clip(xy + tot, 0, 1023), a.crop); x = norm(c); acc = torch.zeros(len(x), 2)
        for k, f in SYM:
            xs, _ = apply_sym(x, torch.zeros(len(x), 2), k, f); acc += inv_sym(net(xs), k, f)
        tot = tot + (acc / len(SYM)).numpy() - fr
        n = np.linalg.norm(tot, axis=1, keepdims=True); tot = tot * np.minimum(1, a.max_shift / np.maximum(n, 1e-6))
    return tot


# Chương trình chính.
def main(a):
    global ARCH
    ARCH = a.arch; torch.set_num_threads(a.threads); st = WORK / "stage4"; ck = WORK / f"t136_center_{a.arch}_c{a.crop}.pt"
    if ck.exists() and not a.retrain:
        net = make_net(a); net.load_state_dict(torch.load(ck)); print(f"dùng lại {ck.name}", flush=True)
    else:
        net = train(a); torch.save(net.state_dict(), ck); print(f"-> {ck}", flush=True)
    raw = pd.read_csv(st / f"pred_{a.pred[0]}.csv"); keep = ~raw.source_gt.to_numpy().astype(bool); df = raw[keep].reset_index(drop=True)
    sh = np.zeros((len(df), 2)); t0 = time.time()
    for k, ((n, s), idx) in enumerate(df.groupby(["image_filename", "split"]).indices.items()):
        sh[idx] = predict(net, a, load(img_file(n, s)), df.iloc[idx][["x", "y"]].to_numpy(float))
        if k % 40 == 0:
            print(f"   dự đoán {k} ảnh ({time.time() - t0:.0f}s)", flush=True)
    vm = (df.split == "val").to_numpy(); dv = df[vm].reset_index(drop=True); y, gxy = match(dv, pd.read_csv(ANN_DIR / "val.csv")); h = y == 1
    T = gxy[h] - to_label(dv[["x", "y"]].to_numpy(float))[h]; d0 = np.linalg.norm(T, axis=1)
    for w in (1.0, 0.5):
        d1 = np.linalg.norm(T - w * sh[vm][h], axis=1)
        print(f"val nút trúng GT, dời ×{w}: |d| trung vị {np.median(d0):.2f} -> {np.median(d1):.2f} | TB {d0.mean():.2f} -> {d1.mean():.2f} | ≤2.5 px {np.mean(d0 <= 2.5):.1%} -> {np.mean(d1 <= 2.5):.1%}", flush=True)
    shifts = {"": sh}
    if a.ft_val:                                                               # fine-tune trên độ lệch thật ở val: 5 fold THEO ẢNH (OOF cho val) + 1 model học cả val (cho test / final)
        imgs = dv.image_filename.to_numpy(); u = np.unique(imgs); fold_of = dict(zip(u, np.random.default_rng(0).permutation(len(u)) % 5))
        cache = {n: load(img_file(n, "val")) for n in u}; G = to_geom(gxy[h]); XY = dv[["x", "y"]].to_numpy(float)[h]; Ih = imgs[h]
        def samp(names):
            return [(cache[n], XY[Ih == n], G[Ih == n]) for n in names if (Ih == n).any()]
        sf = np.zeros((len(df), 2)); rng = np.random.default_rng(1); vidx = np.flatnonzero(vm); t1 = time.time()
        for f in range(5):
            nf = finetune(net, a, samp([n for n in u if fold_of[n] != f]), rng)
            for n in [n for n in u if fold_of[n] == f]:
                ii = vidx[dv.image_filename.to_numpy() == n]; sf[ii] = predict(nf, a, cache[n], df.iloc[ii][["x", "y"]].to_numpy(float))
            print(f"   fine-tune val fold {f} xong ({time.time() - t1:.0f}s)", flush=True)
        na = finetune(net, a, samp(u), rng)
        for (n, s), idx in df[~vm].groupby(["image_filename", "split"]).indices.items():
            ii = np.flatnonzero(~vm)[idx]; sf[ii] = predict(na, a, load(img_file(n, s)), df.iloc[ii][["x", "y"]].to_numpy(float))
        for w in (1.0, 0.5):
            d1 = np.linalg.norm(T - w * sf[vm][h], axis=1)
            print(f"[fine-tune val, OOF] dời ×{w}: |d| trung vị {np.median(d0):.2f} -> {np.median(d1):.2f} | TB {d0.mean():.2f} -> {d1.mean():.2f} | ≤2.5 px {np.mean(d0 <= 2.5):.1%} -> {np.mean(d1 <= 2.5):.1%}", flush=True)
        shifts["ft"] = sf
    for p in a.pred:                                                           # cùng tập nút, cùng thứ tự (chỉ khác det / xác suất)
        r = pd.read_csv(st / f"pred_{p}.csv"); assert (r.node_id.to_numpy() == raw.node_id.to_numpy()).all(), p; ridx = np.flatnonzero(keep)
        for key, v in shifts.items():
            for w in (1.0, 0.5):
                tag = (key or a.tag) + ("" if w == 1 else "50")
                o = r.copy(); o.loc[ridx, "x"] = df.x.to_numpy() + w * v[:, 0]; o.loc[ridx, "y"] = df.y.to_numpy() + w * v[:, 1]
                o.to_csv(st / f"pred_{p}_{tag}.csv", index=False, float_format="%.5f"); print(f"-> pred_{p}_{tag}.csv", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="+", required=True, help="các pred CÙNG tập nút; độ dời tính một lần, áp cho tất cả")
    ap.add_argument("--crop", type=int, default=49, help="LẺ để tâm crop là một pixel (xoay / lật không lệch 1 px)"); ap.add_argument("--sigma", type=float, default=4.5); ap.add_argument("--rep", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--bs", type=int, default=256); ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--iters", type=int, default=2); ap.add_argument("--max_shift", type=float, default=12.0); ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--retrain", action="store_true"); ap.add_argument("--arch", choices=["small", "r18"], default="small")
    ap.add_argument("--tag", default="cnn", help="hậu tố file pred cho model học trên train"); ap.add_argument("--ft_val", action="store_true", help="fine-tune thêm trên độ lệch thật của detector ở val (5 fold theo ảnh) -> hậu tố ft / ft50")
    ap.add_argument("--ft_epochs", type=int, default=8); ap.add_argument("--ft_lr", type=float, default=3e-4)
    main(ap.parse_args())
