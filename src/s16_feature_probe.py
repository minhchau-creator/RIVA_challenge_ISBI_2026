"""BLOCK 16 — So sánh backbone và cách trích đặc trưng bằng LINEAR PROBE (hồi quy softmax trên đặc trưng đóng băng), chia fold theo slide.
Mục đích: trả lời nhanh 'đặc trưng có phải là nút thắt không' mà không phải chạy lại cả pipeline.
Một lần chạy trích đặc trưng cho mọi tế bào có nhãn rồi thử:
   - backbone:    uni (ViT-L/16)   |  uni2-h (ViT-H/14, 8 register token, 1536 chiều)
   - kích cỡ crop (--crops 100 300 ...): crop vuông quanh tâm tế bào, resize về 224
   - cách gộp:    cls | mean (trung bình patch token) | cls+mean | last4cls (CLS của 4 khối cuối nối lại)
   - nối nhiều crop (ví dụ hẹp + rộng)
Đánh giá: 5 fold theo slide (fold lấy từ nodes.csv, như pipeline) -> OOF macro-F1; huấn luyện trên mọi fold rồi chấm trên val hold-out.
Trọng số nhãn cân bằng (1/n_c), weight decay chọn theo OOF (không chọn theo hold-out).

Chạy:  python src/s16_feature_probe.py --backbone uni --crops 100 300
       python src/s16_feature_probe.py --backbone uni2-h --crops 100 300
       python src/s16_feature_probe.py --backbone uni --crops 64 100 160 300 --bs 64   (so kích cỡ crop)
       python src/s16_feature_probe.py --backbone uni --image_level                      (đặc trưng CẢ ẢNH có đoán được loại chủ đạo của ảnh không)
Thử nhỏ:  thêm --nodes_csv nodes_limit.csv --limit_images 40
Kết quả: preprocessed_data/pipeline_ver1/probe_feats/*.npz (đặc trưng), outputs/pipeline_ver1/s16_probe/<backbone>.csv (bảng so sánh)
"""
import argparse
import time
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
import cv2
from tqdm import tqdm
from sklearn.metrics import f1_score, recall_score, precision_recall_fscore_support

from config import WORK, OUT, UNI_DIR, UNI2_DIR, VIT_IN, NUM_CLASSES, ID2CLASS, CLASS2ID, N_FOLDS, SEED, load_image
from s01_preprocess import stainnet_normalize
from s04_crops import crop_pad

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

BACKBONES = {
    "uni": dict(dir=UNI_DIR, kw=dict(model_name="vit_large_patch16_224", img_size=224, patch_size=16, init_values=1e-5, num_classes=0, dynamic_img_size=True)),
    "uni2-h": dict(dir=UNI2_DIR, kw=dict(model_name="vit_giant_patch14_224", img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5,
                                         embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
                                         act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True)),
}


def load_backbone(name, device="cuda"):
    """Khởi tạo trực tiếp trên GPU (fp32) rồi nạp trọng số và chuyển fp16, để không cần RAM CPU gấp đôi."""
    spec = BACKBONES[name]
    with torch.device(device):
        m = timm.create_model(pretrained=False, **spec["kw"])
    m.load_state_dict(torch.load(spec["dir"] / "pytorch_model.bin", map_location="cpu", weights_only=True), strict=True)
    m = m.half().eval()
    for p in m.parameters():
        p.requires_grad = False
    return m


@torch.no_grad()
def forward_multi(m, x):
    """Giống forward_features nhưng trả (cls, patch tokens, CLS của 4 khối cuối nối lại)."""
    x = m.patch_embed(x); x = m._pos_embed(x); x = m.patch_drop(x); x = m.norm_pre(x)
    n = len(m.blocks); last = []
    for i, blk in enumerate(m.blocks):
        x = blk(x)
        if i >= n - 4:
            last.append(m.norm(x)[:, 0])
    x = m.norm(x)
    return x[:, 0], x[:, m.num_prefix_tokens:], torch.cat(last, 1)


@torch.no_grad()
def extract(m, crops, bs):
    """crops uint8 (B, 224, 224, 3) -> dict {cls, mean, last4cls} float16 (CPU)."""
    out = {"cls": [], "mean": [], "last4cls": []}
    dev = next(m.parameters()).device
    for i in range(0, len(crops), bs):
        x = torch.from_numpy(np.ascontiguousarray(crops[i:i + bs])).permute(0, 3, 1, 2).float() / 255
        x = ((x - MEAN) / STD).half().to(dev)
        cls, pt, l4 = forward_multi(m, x)
        out["cls"].append(cls.cpu()); out["mean"].append(pt.float().mean(1).half().cpu()); out["last4cls"].append(l4.cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def to_vit(crop):
    return cv2.resize(crop, (VIT_IN, VIT_IN), interpolation=cv2.INTER_CUBIC if crop.shape[0] < VIT_IN else cv2.INTER_AREA)


# ---------------- hồi quy softmax trên GPU ----------------
def fit_predict(Xtr, ytr, Xte, wd, steps=300, lr=2e-2):
    dev = "cuda"
    Xtr = torch.from_numpy(Xtr.astype(np.float32)).to(dev); Xte = torch.from_numpy(Xte.astype(np.float32)).to(dev)
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    y = torch.from_numpy(ytr).to(dev)
    cnt = torch.bincount(y, minlength=NUM_CLASSES).float().clamp(min=1)
    w = (1.0 / cnt); w = w / (w[y].mean())
    W = torch.zeros(Xtr.shape[1], NUM_CLASSES, device=dev, requires_grad=True); b = torch.zeros(NUM_CLASSES, device=dev, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    for _ in range(steps):
        loss = (F.cross_entropy(Xtr @ W + b, y, reduction="none") * w[y]).mean() + wd * (W ** 2).sum() / NUM_CLASSES
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (Xte @ W + b).argmax(1).cpu().numpy()


def score(y, p):
    rec = recall_score(y, p, average=None, labels=range(NUM_CLASSES), zero_division=0)
    return float(f1_score(y, p, average="macro", labels=sorted(set(y.tolist())), zero_division=0)), float((y == p).mean()), rec


def probe(X, y, fold, wds=(3e-4, 3e-3, 3e-2)):
    """Trả (oof_f1, oof_acc, hold_f1, hold_acc, wd, recall_holdout)."""
    tr_mask = fold >= 0
    best = None; best_oof = None
    for wd in wds:
        oof = np.full(len(y), -1)
        for f in range(N_FOLDS):
            tr, te = tr_mask & (fold != f), fold == f
            if te.any():
                oof[te] = fit_predict(X[tr], y[tr], X[te], wd)
        sel = oof >= 0
        f1, acc, _ = score(y[sel], oof[sel])
        if best is None or f1 > best[0]:
            best = (f1, acc, wd); best_oof = oof.copy()
    f1o, acco, wd = best
    ho = fold == -1
    ho_pred = None
    if ho.any():
        ho_pred = fit_predict(X[tr_mask], y[tr_mask], X[ho], wd)
        f1h, acch, rec = score(y[ho], ho_pred)
    else:
        f1h = acch = float("nan"); rec = np.zeros(NUM_CLASSES)
    probe.last = dict(oof=best_oof, ho_pred=ho_pred)                  # dự đoán để tính precision/recall/F1 từng nhãn
    return f1o, acco, f1h, acch, wd, rec


def per_class_table(y, fold, last, config, backbone):
    """Bảng precision/recall/F1/support theo từng nhãn cho OOF và hold-out."""
    rows = []
    for split, yy, pp in (("OOF", y[last["oof"] >= 0], last["oof"][last["oof"] >= 0]),
                          ("hold-out", y[fold == -1], last["ho_pred"])):
        if pp is None or len(yy) == 0:
            continue
        p, r, f, sup = precision_recall_fscore_support(yy, pp, labels=range(NUM_CLASSES), zero_division=0)
        for c in range(NUM_CLASSES):
            rows.append(dict(backbone=backbone, cấu_hình=config, tập=split, nhãn=ID2CLASS[c], precision=p[c], recall=r[c], f1=f[c], số_mẫu=int(sup[c])))
        rows.append(dict(backbone=backbone, cấu_hình=config, tập=split, nhãn="TRUNG BÌNH (macro)", precision=p.mean(), recall=r.mean(), f1=f.mean(), số_mẫu=int(sup.sum())))
        rows.append(dict(backbone=backbone, cấu_hình=config, tập=split, nhãn="ACCURACY", precision=np.nan, recall=np.nan, f1=np.nan, số_mẫu=int(sup.sum())))
        rows[-1]["precision"] = float((yy == pp).mean())            # gán accuracy vào cột precision của dòng ACCURACY (đọc theo nhãn dòng)
    return rows


# ---------------- trích đặc trưng cho tế bào có nhãn ----------------
def cell_features(m, name, nodes, crops, bs, tag):
    d = WORK / "probe_feats"; d.mkdir(exist_ok=True)
    path = d / f"{tag}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True); return {k: z[k] for k in z.files}
    feats = {f"{c}:{k}": [] for c in crops for k in ("cls", "mean", "last4cls")}
    order = []
    for f, g in tqdm(nodes.groupby("image_filename", sort=True), total=nodes.image_filename.nunique()):
        img = stainnet_normalize(load_image(f))
        xy = g[["x", "y"]].to_numpy()
        for c in crops:
            batch = np.stack([to_vit(crop_pad(img, cx, cy, c)[0]) for cx, cy in xy])
            e = extract(m, batch, bs)
            for k, v in e.items():
                feats[f"{c}:{k}"].append(v)
        order.append(g.index.to_numpy())
    feats = {k: np.concatenate(v) for k, v in feats.items()}
    feats["_index"] = np.concatenate(order)
    np.savez(path, **feats)
    return feats


def run_cells(a):
    nodes = pd.read_csv(WORK / a.nodes_csv)
    nodes = nodes[nodes.y_label >= 0]
    if a.limit_images:
        nodes = nodes[nodes.image_filename.isin(sorted(nodes.image_filename.unique())[:a.limit_images])]
    nodes = nodes.reset_index(drop=True)
    t0 = time.time(); m = load_backbone(a.backbone); print(f"Nạp {a.backbone}: {time.time() - t0:.0f}s | tham số {sum(p.numel() for p in m.parameters()) / 1e6:.0f}M")
    tag = f"{a.backbone}_crops{'-'.join(map(str, a.crops))}_{a.nodes_csv.replace('.csv', '')}{'_L' + str(a.limit_images) if a.limit_images else ''}"
    t0 = time.time(); F_ = cell_features(m, a.backbone, nodes, a.crops, a.bs, tag); print(f"Trích đặc trưng xong ({time.time() - t0:.0f}s) -> {WORK / 'probe_feats' / (tag + '.npz')}")
    idx = F_["_index"]; y = nodes.y_label.to_numpy()[idx]; fold = nodes.fold.to_numpy()[idx]
    print(f"{len(y)} tế bào có nhãn | hold-out {int((fold == -1).sum())} | mốc đoán đại (đông nhất): {np.bincount(y).max() / len(y):.3f}\n")

    sets = {}
    for c in a.crops:
        sets[f"crop {c}: cls"] = F_[f"{c}:cls"]
        sets[f"crop {c}: mean patch"] = F_[f"{c}:mean"]
        sets[f"crop {c}: cls+mean"] = np.concatenate([F_[f"{c}:cls"], F_[f"{c}:mean"]], 1)
        sets[f"crop {c}: cls của 4 khối cuối"] = F_[f"{c}:last4cls"]
    if len(a.crops) > 1:
        sets["nối các crop: cls"] = np.concatenate([F_[f"{c}:cls"] for c in a.crops], 1)
        sets["nối các crop: cls+mean"] = np.concatenate([np.concatenate([F_[f"{c}:cls"], F_[f"{c}:mean"]], 1) for c in a.crops], 1)
    rows = []; pc_rows = []
    print(f"{'đặc trưng':34s} {'chiều':>6s} | OOF F1  acc | HOLD-OUT F1  acc | wd     | recall hold-out")
    for name, X in sets.items():
        f1o, acco, f1h, acch, wd, rec = probe(X.astype(np.float32), y, fold)
        print(f"{name:34s} {X.shape[1]:6d} | {f1o:.3f}  {acco:.3f} | {f1h:.3f}      {acch:.3f} | {wd:.0e} | " + " ".join(f"{ID2CLASS[c][:3]}{rec[c]:.2f}" for c in range(NUM_CLASSES)))
        rows.append(dict(backbone=a.backbone, đặc_trưng=name, chiều=X.shape[1], oof_f1=f1o, oof_acc=acco, holdout_f1=f1h, holdout_acc=acch, wd=wd))
        pc_rows += per_class_table(y, fold, probe.last, name, a.backbone)
    d = OUT / "s16_probe"; d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / f"{a.backbone}_crops{'-'.join(map(str, a.crops))}.csv", index=False)
    pc = pd.DataFrame(pc_rows); pc.to_csv(d / f"{a.backbone}_crops{'-'.join(map(str, a.crops))}_theo_nhan.csv", index=False)
    show = "nối các crop: cls" if "nối các crop: cls" in sets else list(sets)[0]
    print(f"\n=== precision / recall / F1 theo từng nhãn — {a.backbone}, cấu hình '{show}' ===")
    for split in ("OOF", "hold-out"):
        t = pc[(pc.cấu_hình == show) & (pc.tập == split) & (pc.nhãn != "ACCURACY")]
        if t.empty: continue
        acc = pc[(pc.cấu_hình == show) & (pc.tập == split) & (pc.nhãn == "ACCURACY")].precision.iloc[0]
        print(f"[{split}] accuracy {acc:.3f}")
        print(t[["nhãn", "precision", "recall", "f1", "số_mẫu"]].round(3).to_string(index=False))
    print("\nMỐC để so: giai đoạn 1 của pipeline có OOF macro-F1 ≈ 0,30 và hold-out ≈ 0,34 (fold theo slide).")


# ---------------- đặc trưng cả ảnh -> loại chủ đạo của ảnh ----------------
def run_image_level(a):
    nodes = pd.read_csv(WORK / a.nodes_csv)
    lab = nodes[nodes.y_label >= 0]
    names = sorted(lab.image_filename.unique())
    if a.limit_images:
        names = names[:a.limit_images]
    m = load_backbone(a.backbone)
    X, dom, fold, purity = [], [], [], []
    for f in tqdm(names):
        img = stainnet_normalize(load_image(f)); S = img.shape[0]; t = S // 4
        tiles = np.stack([to_vit(img[i * t:(i + 1) * t, j * t:(j + 1) * t]) for i in range(4) for j in range(4)])
        e = extract(m, tiles, 16)
        X.append(np.concatenate([e["cls"].astype(np.float32).mean(0), e["mean"].astype(np.float32).mean(0)]))
        g = lab[lab.image_filename == f]; cnt = np.bincount(g.y_label, minlength=NUM_CLASSES)
        dom.append(int(cnt.argmax())); purity.append(cnt.max() / len(g)); fold.append(int(g.fold.iloc[0]))
    X, dom, fold = np.stack(X), np.array(dom), np.array(fold)
    print(f"{len(X)} ảnh | loại chủ đạo: {pd.Series(dom).map(ID2CLASS).value_counts().to_dict()} | mốc đoán đại: {np.bincount(dom).max() / len(dom):.3f}")
    f1o, acco, f1h, acch, wd, rec = probe(X, dom, fold)
    print(f"Đoán loại chủ đạo của ảnh từ đặc trưng cả ảnh: OOF macro-F1 {f1o:.3f} acc {acco:.3f} | hold-out macro-F1 {f1h:.3f} acc {acch:.3f} (wd {wd:.0e})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="uni", choices=list(BACKBONES))
    ap.add_argument("--crops", type=int, nargs="+", default=[100, 300])
    ap.add_argument("--nodes_csv", default="nodes.csv")
    ap.add_argument("--limit_images", type=int, default=0)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--image_level", action="store_true")
    a = ap.parse_args()
    run_image_level(a) if a.image_level else run_cells(a)
