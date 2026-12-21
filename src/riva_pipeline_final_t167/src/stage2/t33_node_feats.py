"""TẦNG 3 · bước cuối — Vector đặc trưng cho MỌI tế bào (kể cả y = -1 và ảnh test), tính 1 lần, lưu theo ảnh (nút của đồ thị tầng 4):
   [CLS UNI2-h (crop 128) ‖ hình thái ‖ xác suất tầng 3] + điểm thứ bậc
- Nếu tầng 3 có lớp 9 'không nhãn': logit = log p(lớp | có nhãn) (8 lớp, đã chuẩn hoá lại), plab = 1 - p(không nhãn) lưu riêng.
  Không có lớp 9: plab = 1.
- Ảnh train thuộc fold f: dùng model fold f (chưa thấy ảnh này) -> xác suất OOF (không rò rỉ nhãn).
- Ảnh val / test: trung bình xác suất của mọi model fold.
- --variants 0 1 ... 7: lưu thêm biến thể lật/xoay (tầng 4 dùng để augment / TTA); mặc định chỉ biến thể 0.

Chạy:  python -u src/stage2/t33_node_feats.py [--variants 0 1 2 3 4 5 6 7]
Thử nhỏ:  --backbone tiny --device cpu --limit_images 3
Kết quả: <RIVA3_WORK>/node_feats/<ảnh>.npz : node_id, xy, det_score, y_label, source_gt, fold, split, variants,
         cls (N, V, D) fp16, morph (N, M), logit (N, V, 8) = log xác suất, ord (N, V)
"""
# THƯ VIỆN (xuất vector cho từng tế bào, bản cũ)
import argparse
import os

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from config import WORK, N_FOLDS, load_image, load_mask
from features import load_backbone, tokens_for, morph_raw, morph_features
from t31_fusion import FusionNet, N_CLS

OUT_DIR = WORK / "node_feats"


# Nạp mô hình các fold.
def load_fold_models(dev):
    models = {}
    for f in range(N_FOLDS):
        p = WORK / os.environ.get("RIVA3_ST3", "stage3") / f"fold{f}.pt"
        if p.exists():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            net = FusionNet(ck["D"], d=ck["d"], layers=ck["layers"], grid=ck["grid"], pretrained_cnn=False, n_out=ck.get("n_out", N_CLS),
                            drop_src=ck.get("drop_src", ()))
            net.load_state_dict(ck["state"]); models[f] = net.to(dev).eval()
    assert models, "chưa có stage3/fold*.pt (chạy t32 trước)"
    return models


# Xác suất của tầng 3.
@torch.no_grad()
def stage3_probs(models, t, fold, dev, bs=256):
    """t: dict token của tokens_for. Trả log xác suất (N, 8) và điểm thứ bậc (N,)."""
    use = [models[fold]] if fold in models else list(models.values())
    P, O = [], []
    for net in use:
        ps, os_ = [], []
        for i in range(0, len(t["cls"]), bs):
            inp = [torch.from_numpy(t[k][i:i + bs]).to(dev) for k in ("tok_n", "val_n", "tok_c", "val_c", "tok_x", "val_x", "crop128")]
            inp = [x.float() if x.dtype == torch.float16 else x for x in inp]
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                _, lg, od = net(*inp)
            ps.append(torch.softmax(lg.float(), 1).cpu().numpy()); os_.append(od.float().cpu().numpy())
        P.append(np.concatenate(ps)); O.append(np.concatenate(os_))
    P = np.mean(P, 0)
    plab = 1 - P[:, N_CLS] if P.shape[1] > N_CLS else np.ones(len(P))
    P8 = P[:, :N_CLS] / P[:, :N_CLS].sum(1, keepdims=True)                 # p(lớp | có nhãn)
    return np.log(P8 + 1e-8), np.mean(O, 0), plab


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", default="nodes.csv"); ap.add_argument("--backbone", default="uni2-h")
    ap.add_argument("--variants", type=int, nargs="+", default=[0]); ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--limit_images", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true", help="ghi đè file đã có (BẮT BUỘC khi đã train lại tầng 3)")
    ap.add_argument("--out", default="node_feats", help="thư mục kết quả trong RIVA3_WORK")
    a = ap.parse_args()
    nodes = pd.read_csv(WORK / a.nodes)
    names = sorted(nodes.image_filename.unique())
    if a.limit_images:
        keep = []
        for s in ("train", "val", "test"):
            keep += sorted(nodes[nodes.split == s].image_filename.unique())[:a.limit_images]
        names = keep
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    backbone = load_backbone(a.backbone, str(dev)); models = load_fold_models(dev)
    nuc = pd.read_csv(WORK / "nuclei.csv")
    by_nuc = dict(tuple(nuc[nuc.image_filename.isin(set(names))].groupby("image_filename")))
    OUT_DIR = WORK / a.out
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_img = dict(tuple(nodes[nodes.image_filename.isin(set(names))].groupby("image_filename")))
    for f in tqdm(names):
        out = OUT_DIR / (f + ".npz")
        if out.exists() and not a.overwrite:
            continue
        g = by_img[f].reset_index(drop=True)
        fold = int(g.fold.iloc[0]); xy = g[["x", "y"]].to_numpy()
        img = load_image(f)
        cls, lgs, ords, plabs = [], [], [], []
        for v in a.variants:
            t = tokens_for(backbone, img, xy, v, str(dev), a.bs)
            lg, od, pl = stage3_probs(models, t, fold, dev)
            cls.append(t["cls"]); lgs.append(lg); ords.append(od); plabs.append(pl)
        r, h = morph_raw(xy, load_mask(f), by_nuc.get(f))
        np.savez(out, node_id=g.node_id.to_numpy(), xy=xy.astype(np.float64), det_score=g.det_score.to_numpy(np.float32),
                 y_label=g.y_label.to_numpy(np.int64), source_gt=(g.source == "gt_added").to_numpy(), fold=fold,
                 split=str(g.split.iloc[0]), variants=np.array(a.variants),
                 cls=np.stack(cls, 1).astype(np.float16), morph=morph_features(r, h),
                 logit=np.stack(lgs, 1).astype(np.float32), ord=np.stack(ords, 1).astype(np.float32),
                 plab=np.stack(plabs, 1).astype(np.float32))
    print(f"-> {OUT_DIR} ({len(names)} ảnh)")
