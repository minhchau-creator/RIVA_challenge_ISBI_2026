"""E1 · ENCODER ĐÚNG MIỀN PAP CÓ NHÌN RA CẶP KHÓ TỐT HƠN UNI2-h KHÔNG? (probe ĐÓNG BĂNG, không LoRA -> so công bằng)
Tế bào = MỌI điểm GT train + val (~16k). Crop quanh tâm 2 tỉ lệ: v224 = 224 px gốc, v448 = 448 px thu về 224 (nếu RIVA ~40x thì v448 ≈ 20x như UniCAS).
Encoder: uni2 (UNI2-h, H&E) · unicas (UniCAS, 48k WSI cổ tử cung, timm ViT-L/16, 20x) · cervixfm (CervixFM, DINOv2 ViT-L/16, 18k WSI cổ tử cung).
dump: lưu CLS và trung bình token ảnh -> <WORK>/t109/<enc>_<view>_{cls,mean}.npy (float16) + meta.csv
eval: hồi quy logistic (chuẩn hoá, class_weight balanced) CV 5 fold THEO SLIDE (fold giống pipeline) -> macro AUC, balanced acc, AUC cặp khó
      (p_b / (p_a + p_b) trên tế bào lớp a, b), AP từng lớp. -> <OUT>/t109_fm_probe/results.csv
Chạy:  python -u .../t109_fm_probe.py dump --enc uni2 unicas cervixfm ;  python -u .../t109_fm_probe.py eval
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import WORK, OUT, ROOT, CLASSES, SEED, load_annotations, load_image, to_geom   # noqa: E402

D = WORK / "t109"; RES = OUT / "t109_fm_probe"
VIEWS = {"v224": 224, "v448": 448}
PAIRS = [("HSIL", "ASCH"), ("LSIL", "ASCUS"), ("NILM", "INFL"), ("HSIL", "SCC"), ("ENDO", "HSIL"), ("INFL", "LSIL"), ("NILM", "ASCUS")]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)   # cả 3 model dùng chuẩn ImageNet


def meta():
    from t18_match_nodes import assign_folds, slide_of
    ann = load_annotations(); fold_of = assign_folds(ann); ann = ann[ann.split.isin(["train", "val"])].reset_index(drop=True); xy = to_geom(ann[["x", "y"]].to_numpy())
    return pd.DataFrame(dict(image_filename=ann.image_filename, split=ann.split, slide=ann.image_filename.map(slide_of), fold=ann.image_filename.map(fold_of),
                             gx=xy[:, 0], gy=xy[:, 1], cls=ann.class_name))


def load_encoder(name, a, dev):
    """Trả (model, f) với f(x chuẩn hoá) -> (cls (N, D), mean token ảnh (N, D))."""
    if name == "uni2":
        from features import load_backbone
        m = load_backbone("uni2-h", str(dev)); npt = m.num_prefix_tokens
        def f(x):
            t = m.forward_features(x.to(next(m.parameters()).dtype)).float()
            return t[:, 0], t[:, npt:].mean(1)
        return m, f
    if name == "unicas":
        import functools
        import timm
        params = dict(patch_size=16, embed_dim=1024, depth=24, num_heads=16, init_values=1e-05, mlp_ratio=2.671875 * 2,
                      mlp_layer=functools.partial(timm.layers.mlp.GluMlp, gate_last=False), act_layer=torch.nn.SiLU, no_embed_class=False, img_size=224, num_classes=0, in_chans=3)
        m = timm.models.VisionTransformer(**params); r = m.load_state_dict(torch.load(a.unicas, map_location="cpu"), strict=False)
        print(f"[unicas] missing {len(r.missing_keys)} {r.missing_keys[:5]} | unexpected {len(r.unexpected_keys)} {r.unexpected_keys[:5]}", flush=True)
        assert not r.missing_keys, "UniCAS: thiếu khoá -> trọng số KHÔNG nạp đúng, dừng"
        m = m.to(dev).eval().half(); npt = m.num_prefix_tokens
        def f(x):
            t = m.forward_features(x.half()).float()
            return t[:, 0], t[:, npt:].mean(1)
        return m, f
    if name == "cervixfm":
        from omegaconf import OmegaConf
        sys.path.insert(0, str(a.cervixfm))
        from model.vision_transformer import vit_large
        c = OmegaConf.load(Path(a.cervixfm) / "config/custom_test.yaml").student
        m = vit_large(patch_size=c.patch_size, init_values=c.layerscale, ffn_layer=c.ffn_layer, block_chunks=c.block_chunks, qkv_bias=c.qkv_bias, proj_bias=c.proj_bias,
                      ffn_bias=c.ffn_bias, num_register_tokens=c.num_register_tokens, interpolate_offset=c.interpolate_offset, interpolate_antialias=c.interpolate_antialias)
        r = m.load_state_dict(torch.load(Path(a.cervixfm) / "pretrained/CervixFM.pth", map_location="cpu"), strict=False)
        print(f"[cervixfm] missing {len(r.missing_keys)} {r.missing_keys[:5]} | unexpected {len(r.unexpected_keys)} {r.unexpected_keys[:5]}", flush=True)
        assert not [k for k in r.missing_keys if "mask_token" not in k], "CervixFM: thiếu khoá -> trọng số KHÔNG nạp đúng, dừng"
        m = m.to(dev).eval()
        def f(x):
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                o = m.forward_features(x)
            return o["x_norm_clstoken"].float(), o["x_norm_patchtokens"].float().mean(1)
        return m, f
    raise ValueError(name)


@torch.no_grad()
def dump(a, dev):
    from geom import extract_patches
    D.mkdir(parents=True, exist_ok=True); M = meta(); M.to_csv(D / "meta.csv", index=False)
    print(f"[t109] {len(M)} tế bào GT, {M.slide.nunique()} slide | " + ", ".join(f"{c} {n}" for c, n in M.cls.value_counts().items()), flush=True)
    groups = list(M.groupby("image_filename", sort=False).indices.items())
    for name in a.enc:
        t0 = time.time(); m, f = load_encoder(name, a, dev); out = {}
        for v, px in VIEWS.items():
            C, Mn = None, None
            for n, (fn, idx) in enumerate(groups):
                img = load_image(fn); p, _ = extract_patches(img, M[["gx", "gy"]].to_numpy()[idx], px, fill=255.0)
                for s in range(0, len(idx), a.bs):
                    x = F.interpolate(p[s:s + a.bs] / 255.0, size=(224, 224), mode="bilinear", antialias=True, align_corners=False).to(dev)
                    c, mn = f((x - MEAN.to(dev)) / STD.to(dev)); c, mn = c.cpu().numpy(), mn.cpu().numpy()
                    if C is None:
                        C = np.zeros((len(M), c.shape[1]), np.float16); Mn = np.zeros_like(C)
                    C[idx[s:s + a.bs]], Mn[idx[s:s + a.bs]] = c, mn
                if (n + 1) % 200 == 0:
                    print(f"[t109] {name} {v}: ảnh {n + 1}/{len(groups)} | {(time.time() - t0) / 60:.1f} phút", flush=True)
            np.save(D / f"{name}_{v}_cls.npy", C); np.save(D / f"{name}_{v}_mean.npy", Mn)
            print(f"[t109] -> {name}_{v}: {C.shape} | {(time.time() - t0) / 60:.1f} phút", flush=True)
        del m; torch.cuda.empty_cache()


def eval_(a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline
    M = pd.read_csv(D / "meta.csv"); y = M.cls.map({c: i for i, c in enumerate(CLASSES)}).to_numpy(); fold = M.fold.to_numpy(); RES.mkdir(parents=True, exist_ok=True); rows = []
    feats = sorted(p.name[:-4] for p in D.glob("*_v*_*.npy"))
    for nm in feats + sorted({f.rsplit("_", 1)[0] + "_cm" for f in feats if f.endswith("_cls")}):
        X = np.concatenate([np.load(D / f"{nm[:-3]}_cls.npy"), np.load(D / f"{nm[:-3]}_mean.npy")], 1) if nm.endswith("_cm") else np.load(D / f"{nm}.npy")
        X = X.astype(np.float32); P = np.zeros((len(y), len(CLASSES))); t0 = time.time()
        for g in sorted(np.unique(fold)):
            tr, te = fold != g, fold == g
            clf = make_pipeline(StandardScaler(), PCA(a.pca, random_state=SEED), LogisticRegression(C=a.C, max_iter=a.max_iter, tol=1e-3, class_weight="balanced"))
            P[te] = clf.fit(X[tr], y[tr]).predict_proba(X[te]); print(f"   {nm} nhóm fold {g}: {time.time() - t0:.0f}s", flush=True)
        r = dict(feat=nm, macro_auc=roc_auc_score(y, P, multi_class="ovr", average="macro"), bal_acc=balanced_accuracy_score(y, P.argmax(1)))
        for c, k in zip(CLASSES, range(len(CLASSES))):
            r[f"AP_{c}"] = average_precision_score(y == k, P[:, k])
        for pa, pb in PAIRS:
            ia, ib = CLASSES.index(pa), CLASSES.index(pb); s = (y == ia) | (y == ib)
            r[f"{pb}/{pa}"] = roc_auc_score(y[s] == ib, P[s, ib] / (P[s, ia] + P[s, ib] + 1e-12))
        rows.append(r); print(f"[t109] {nm:22s} macro AUC {r['macro_auc']:.3f} | bal acc {r['bal_acc']:.3f} | " + " ".join(f"{pb}/{pa} {r[f'{pb}/{pa}']:.3f}" for pa, pb in PAIRS) + f" ({time.time() - t0:.0f}s)", flush=True)
    T = pd.DataFrame(rows).set_index("feat"); T.to_csv(RES / "results.csv", float_format="%.4f")
    pd.set_option("display.width", 250); print("\n" + T.round(3).to_string()); print("->", RES / "results.csv", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dump", "eval"]); ap.add_argument("--enc", nargs="+", default=["uni2", "unicas", "cervixfm"])
    ap.add_argument("--unicas", default=str(ROOT / "checkpoints/unicas/UniCAS.pth")); ap.add_argument("--cervixfm", default=str(ROOT / "checkpoints/CervixFM"))
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--pca", type=int, default=256); ap.add_argument("--C", type=float, default=0.5); ap.add_argument("--max_iter", type=int, default=300)
    a = ap.parse_args(); torch.manual_seed(SEED)
    dump(a, torch.device("cuda" if torch.cuda.is_available() else "cpu")) if a.cmd == "dump" else eval_(a)
