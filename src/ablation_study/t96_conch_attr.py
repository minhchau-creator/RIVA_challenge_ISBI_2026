"""v7 #14 · CONCH LÀM BỘ PHÁT HIỆN THUỘC TÍNH (concept bottleneck). Vision encoder thứ hai, VAI TRÒ KHÁC UNI2-h: không phân loại, chỉ chấm điểm các khái niệm
hình thái có tên gọi (N:C, bào tương, màu nhuộm, cụm, bạch cầu, quầng sáng, các loại tế bào khác...). Ảnh và văn bản của CONCH đã được căn chỉnh khi pretrain,
nên điểm = cos(CONCH_ảnh(crop), CONCH_văn_bản(thuộc tính)) là "tế bào này có thuộc tính k đến đâu". Không voting; điểm đi vào head cây v6 như nhóm đặc trưng K.
Hai crop / nút: 224 px (tế bào) và 448 px (ngữ cảnh: cụm, mật độ, bạch cầu xung quanh), cả hai đưa về cỡ đầu vào của CONCH.
Bước:
  dump : GPU. Embedding ảnh CONCH (512, đã chuẩn hoá) cho mọi nút t76 (train / val / test), 2 crop -> <WORK>/t76/<save>/t96_img{224,448}.npy
  attr : CPU. Mã hoá ~40 thuộc tính, tính điểm, CỔNG: thuộc tính có đúng chiều y văn không (AUC theo cặp lớp, trên nút có nhãn);
         probe: UNI2-h (z) đã chứa điểm thuộc tính chưa (R² ridge). Lưu nhóm K (điểm thuộc tính) và Ki (PCA 32 của embedding ảnh CONCH, ĐỐI CHỨNG) cho t90.
Cần: export CONCH_CKPT=~/ai4cytology/models/checkpoints/conch/pytorch_model.bin
Chạy:  python -u src/ablation_study/t96_conch_attr.py dump
       python -u src/ablation_study/t96_conch_attr.py attr
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, CLASSES, SEED   # noqa: E402

RES = OUT / "t96_conch_attr"; BG = len(CLASSES)
TEMPLATES = ["a Pap smear image of {}", "cytology image showing {}", "{}"]
# Thuộc tính: câu ngắn, khẳng định, nhìn thấy được, không tên lớp Bethesda (để điểm là KHÁI NIỆM, không phải nhãn).
ATTR = {
    # nhân
    "nuc_small_pale": "a small round pale nucleus", "nuc_large": "a large nucleus", "nuc_dark": "a very dark hyperchromatic nucleus",
    "nuc_irregular": "an irregular wrinkled nuclear membrane", "chrom_coarse": "coarse granular chromatin", "nucleolus": "a prominent nucleolus",
    "binuc": "two nuclei in one cell", "nuc_ink": "an ink black pyknotic nucleus",
    # tỉ lệ N:C, bào tương
    "nc_high": "a high nuclear to cytoplasmic ratio", "nc_low": "a low nuclear to cytoplasmic ratio", "cyto_abundant": "abundant cytoplasm", "cyto_scant": "scant cytoplasm",
    "cyto_pink": "pink orange cytoplasm", "cyto_blue": "blue green cytoplasm", "cyto_keratin": "bright orange keratinized cytoplasm", "cyto_vacuole": "vacuolated cytoplasm",
    "halo": "a clear perinuclear halo", "rim_thick": "a thick dense rim of cytoplasm",
    # hình dạng, cỡ
    "cell_flat_large": "a large flat polygonal cell", "cell_small_round": "a small round cell", "cell_spindle": "a spindle shaped cell",
    "pleomorphic": "a bizarre pleomorphic cell", "tadpole": "a tadpole shaped cell",
    # sắp xếp, ngữ cảnh
    "single": "a single isolated cell", "sheet": "a flat sheet of cells", "cluster_3d": "a tight three dimensional cluster of cells",
    "crowded_dark": "a crowded group of overlapping dark cells", "anisocytosis": "cells varying in size and shape",
    "neutrophils": "many neutrophils", "necrosis": "necrotic debris and blood", "clean_bg": "a clean background",
    # các loại tế bào khác (giúp tách nhiễu / nhận diện tế bào lẫn)
    "x_neutrophil": "a neutrophil", "x_lymphocyte": "a lymphocyte", "x_histiocyte": "a histiocyte", "x_endocervical": "an endocervical columnar cell",
    "x_bare_nucleus": "a bare nucleus", "x_mucus": "mucus strands", "x_endometrial": "a cluster of endometrial cells", "x_bacteria": "bacteria",
}
# CỔNG: (thuộc tính, lớp nên CAO hơn, lớp nên THẤP hơn) theo y văn
CHECKS = [("nc_high", "HSIL", "NILM"), ("nc_high", "ASCH", "INFL"), ("nc_low", "NILM", "HSIL"), ("cyto_abundant", "LSIL", "HSIL"), ("cyto_scant", "HSIL", "LSIL"),
          ("cyto_keratin", "SCC", "HSIL"), ("nuc_ink", "SCC", "HSIL"), ("pleomorphic", "SCC", "HSIL"), ("necrosis", "SCC", "HSIL"),
          ("cluster_3d", "ENDO", "NILM"), ("cluster_3d", "ENDO", "SCC"), ("x_endometrial", "ENDO", "HSIL"), ("cell_small_round", "ENDO", "LSIL"),
          ("neutrophils", "INFL", "NILM"), ("halo", "LSIL", "NILM"), ("binuc", "LSIL", "NILM"), ("nuc_large", "LSIL", "INFL"),
          ("nuc_dark", "HSIL", "INFL"), ("nuc_irregular", "HSIL", "INFL"), ("nuc_small_pale", "NILM", "HSIL"), ("cell_flat_large", "NILM", "HSIL")]


def load_conch(dev):
    from conch.open_clip_custom import create_model_from_pretrained
    ck = os.environ.get("CONCH_CKPT", "")
    model, prep = (create_model_from_pretrained("conch_ViT-B-16", checkpoint_path=ck) if ck else
                   create_model_from_pretrained("conch_ViT-B-16", "hf_hub:MahmoodLab/conch", hf_auth_token=os.environ.get("HF_TOKEN")))
    size, mean, std = 448, (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
    for t in getattr(prep, "transforms", []):                                   # lấy đúng cỡ / chuẩn hoá của CONCH nếu đọc được
        if type(t).__name__ == "Normalize":
            mean, std = tuple(t.mean), tuple(t.std)
        if type(t).__name__ in ("Resize", "CenterCrop"):
            sz = t.size if isinstance(t.size, int) else t.size[0]; size = int(sz)
    return model.to(dev).eval(), size, torch.tensor(mean).view(1, 3, 1, 1), torch.tensor(std).view(1, 3, 1, 1)


def enc_img(model, x):
    try:
        return model.encode_image(x, proj_contrast=True, normalize=True)
    except TypeError:
        return F.normalize(model.encode_image(x), dim=-1)


@torch.no_grad()
def dump(a, dev):
    from numpy.lib.format import open_memmap
    from tqdm import tqdm
    from geom import extract_patches
    from t62_mslora import raw_image
    D = WORK / "t76" / a.save; K = pd.read_csv(D / "keepers.csv"); XY = K[["x", "y"]].to_numpy(); model, size, mean, std = load_conch(dev); mean, std = mean.to(dev), std.to(dev)
    print(f"CONCH: đầu vào {size} px | {len(K)} nút, {K.image_filename.nunique()} ảnh | crop {a.crops}", flush=True)
    outs = {px: open_memmap(D / f"t96_img{px}.npy", mode="w+", dtype=np.float16, shape=(len(K), 512)) for px in a.crops}; t0 = time.time()
    for f, idx in tqdm(K.groupby("image_filename", sort=False).indices.items(), desc="CONCH dump", mininterval=30):
        img = raw_image(f)
        for px in a.crops:
            for i in range(0, len(idx), a.bs):
                j = idx[i:i + a.bs]; p, _ = extract_patches(img, XY[j], px, fill=255.0)
                x = F.interpolate(p.to(dev) / 255.0, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
                with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                    e = enc_img(model, (x - mean) / std)
                outs[px][j] = e.float().cpu().numpy().astype(np.float16)
    for o in outs.values():
        o.flush()
    print(f"-> {D}/t96_img*.npy ({time.time() - t0:.0f}s)", flush=True)


@torch.no_grad()
def text_emb(dev):
    from conch.open_clip_custom import get_tokenizer, tokenize
    model, *_ = load_conch(dev); tok = get_tokenizer(); out = []
    for k, phrase in ATTR.items():
        e = model.encode_text(tokenize(texts=[t.format(phrase) for t in TEMPLATES], tokenizer=tok).to(dev)).float()
        e = F.normalize(e, dim=-1).mean(0); out.append(F.normalize(e, dim=0).cpu().numpy())
    return np.stack(out)


def attr(a, dev):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    D = WORK / "t76" / a.save; K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum()); RES.mkdir(parents=True, exist_ok=True)
    Tt = text_emb(dev); names = list(ATTR); Y = K.Y.to_numpy(); lab = Y < BG; feats, cols = [], []
    for px in a.crops:
        I = np.load(D / f"t96_img{px}.npy").astype(np.float32); S = I @ Tt.T                     # cos (cả hai đã chuẩn hoá)
        S = S - S.mean(1, keepdims=True)                                                          # bỏ độ lệch chung của từng crop -> so tương đối giữa các thuộc tính
        feats.append(S); cols += [f"{n}@{px}" for n in names]
    Kf = np.concatenate(feats, 1).astype(np.float32); np.save(D / "t96_attr.npy", Kf)
    Iall = np.concatenate([np.load(D / f"t96_img{px}.npy").astype(np.float32) for px in a.crops], 1)
    pca = PCA(32, random_state=SEED).fit(Iall[:nt]); np.save(D / "t96_imgpca.npy", pca.transform(Iall).astype(np.float32))
    print(f"nhóm K: {Kf.shape} -> t96_attr.npy | đối chứng Ki: PCA 32 embedding ảnh CONCH (giữ {pca.explained_variance_ratio_.sum():.0%}) -> t96_imgpca.npy", flush=True)
    rows = []                                                                                     # CỔNG: thuộc tính có đúng chiều y văn không
    for k, hi, lo in CHECKS:
        for px in a.crops:
            j = cols.index(f"{k}@{px}"); m = lab & np.isin(Y, [CLASSES.index(hi), CLASSES.index(lo)])
            rows.append(dict(thuoc_tinh=k, cao_hon=hi, thap_hon=lo, crop=px, auc=roc_auc_score(Y[m] == CLASSES.index(hi), Kf[m, j]), n=int(m.sum())))
    G = pd.DataFrame(rows); pd.set_option("display.width", 220)
    print("\nCỔNG: AUC đúng chiều y văn (> .5 = đúng; >= .65 = rõ; < .5 = NGƯỢC):\n" + G.pivot_table(index=["thuoc_tinh", "cao_hon", "thap_hon"], columns="crop", values="auc").round(3).to_string())
    best = G.groupby(["thuoc_tinh", "cao_hon", "thap_hon"]).auc.max()
    print(f"\nTổng {len(best)} kiểm tra: đúng chiều {int((best > .5).sum())}, rõ (>= .65) {int((best >= .65).sum())}, ngược (< .45) {int((best < .45).sum())}", flush=True)
    G.to_csv(RES / "gate.csv", index=False, float_format="%.4f")
    try:                                                                                          # UNI2-h (z) đã chứa các thuộc tính này chưa?
        Zt = np.asarray(np.load(D / "z_train.npy", mmap_mode="r"), dtype=np.float32); fold = K.fold.to_numpy()[:nt]; idx = np.flatnonzero(lab[:nt])
        Yk = Kf[:nt][idx]; Xz = Zt[idx]; pr = np.zeros_like(Yk)
        for g in np.unique(fold[idx]):                                                            # 1 ridge nhiều đầu ra / fold
            tr, te = fold[idx] != g, fold[idx] == g; pr[te] = Ridge(alpha=10.0).fit(Xz[tr], Yk[tr]).predict(Xz[te])
        r2 = 1 - ((Yk - pr) ** 2).sum(0) / ((Yk - Yk.mean(0)) ** 2).sum(0)
        P = pd.Series(r2, index=cols).sort_values()
        print(f"\nProbe UNI2-h -> thuộc tính CONCH (R², CV): trung vị {P.median():.2f}. Thấp = thông tin MỚI với UNI2-h. 8 thấp nhất:\n" + P.head(8).round(2).to_string() + "\n8 cao nhất:\n" + P.tail(8).round(2).to_string())
        P.to_csv(RES / "probe_uni.csv", float_format="%.4f")
    except Exception as e:
        print("bỏ qua probe:", e)
    print("->", RES, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dump", "attr"]); ap.add_argument("--save", default="ms_bg"); ap.add_argument("--crops", type=int, nargs="+", default=[224, 448])
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--device", default="cuda")
    a = ap.parse_args(); dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    {"dump": dump, "attr": attr}[a.cmd](a, dev)
