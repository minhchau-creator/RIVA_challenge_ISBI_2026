"""v5 · MS-LoRA: UNI2-h + LoRA đọc CHUNG một chuỗi token của nhiều góc nhìn (đa tỉ lệ) quanh cùng một tâm tế bào. Chỉ dữ liệu RIVA.
- Góc nhìn (--views tên:px:đầu_vào): crop px x px quanh tâm THỰC (dưới pixel, extract_patches, nền trắng ngoài ảnh) trên ảnh GỐC
  -> resize đầu_vào (bội của patch 14). Mỗi góc nhìn: patch embed + pos. embedding nội suy riêng + CLS + register riêng
  + scale embedding học được; ghép mọi góc nhìn thành 1 chuỗi -> các khối ViT (self-attention = attention CHÉO tỉ lệ) -> z = [CLS_1 ‖ CLS_2 ...].
  A0' = ctx:224:224 (1 góc nhìn, cùng code) · A1 = ctx:256:224 nuc:64:112 · A1b = + cell:128:112 · A1c = nuc:96:168 · A2 = ctx:320:224.
- Head lớp: phẳng (8 lớp) hoặc --hier: cây Bethesda {NILM, ENDO, INFL, BẤT THƯỜNG} -> {thấp: ASCUS, LSIL | cao: HSIL, ASCH, SCC},
  log p(lá) = tổng log xác suất có điều kiện dọc cây; loss = NLL(lá) (= tổng CE từng nút) + 0.5 · BCE thứ bậc (ORD_TARGET).
- --neg_ratio > 0: head p_obj (sigmoid, KHÔNG tham gia chọn lớp) học detection THẬT vs NỀN: mẫu âm = detection của nodes.csv cách mọi GT
  > --far_px (bản trùng gần GT không làm mẫu âm), lấy ∝ det_score; loss lớp chỉ tính trên mẫu dương.
- --obj_from <tên>: train RIÊNG head p_obj (MLP nếu --obj_mlp) trên model <tên> đã train xong, ĐÓNG BĂNG encoder LoRA + head lớp
  (phân loại giữ nguyên, không còn tranh chấp giữa 2 nhiệm vụ); chỉ loss BCE p_obj, chọn bước theo AUC p_obj.
- --bg (bước 2, kiểu VarifocalNet): head lớp có thêm lớp NỀN (9 lớp, softmax chung). Mẫu = điểm GT (q = 1) + detection THẬT cách GT
  <= --pos_px (nhãn mềm q = IoU box 100 px của detection với box GT gần nhất -> q · lớp GT + (1 - q) · nền) + detection nền > --far_px (nền).
  Lúc predict: p(lớp | tế bào) = p_c / (1 - p_nền) ghi ra logit, plab = 1 - p_nền -> t51 --gamma 1 = xác suất chung 9 lớp.
- --nbr_eps (cùng --bg): nhãn mềm theo LỚP LÂN CẬN cho các lớp Bethesda nhập nhằng (NBR): nhãn c -> (1 - eps) · c + eps chia đều
  cho các lớp lân cận (ASCUS -> NILM, LSIL · ASCH -> HSIL, NILM · HSIL -> ASCH, SCC · SCC -> HSIL · LSIL -> ASCUS), như label smoothing
  của Mariya et al. (Cancer Med 2021) nhưng chỉ giữa các lớp bác sĩ hay bất đồng (BIRST: ASC-H, ASC-US đồng thuận thấp nhất).
- --trainval (bản nộp cuối): ảnh val RIVA cũng được chia vào 5 fold theo slide và dùng để TRAIN (thêm ~20 % tế bào có nhãn);
  không còn val để đo -> mọi tham số hậu xử lý phải giữ cố định như bản đã chọn trên val (t51 với đúng 1 giá trị mỗi tham số).
- --hard_oof: lặp cặp nhầm (HSIL↔ASCH↔SCC, INFL↔NILM/LSIL) x --hard_mult theo dự đoán OOF của lần chạy trước (oof_<tên>.csv).
- 5 fold theo SLIDE (t18.assign_folds), chỉ ảnh train; chọn bước có macro-F1 (8 nhãn) cao nhất trên fold giữ lại; augment: 1 trong 8 lật / xoay
  (CÙNG phép cho mọi góc nhìn) + jitter màu nhẹ (cùng hệ số). Đo thêm macro-F1 trên val RIVA chính thức (không dùng để chọn).
- --predict: mọi nút (nodes.csv) của --splits -> <RIVA3_WORK>/stage4/pred_<--pred_name>.csv (định dạng t42): logit = log p(lớp) trung bình
  5 fold, plab = p_obj (1 nếu không có head) -> t51 --gamma dùng p_obj trong conf.

Chạy:  python -u src/stage2/t62_mslora.py --save ms_a0 --views ctx:224:224 --folds 0
       python -u src/stage2/t62_mslora.py --save ms_a1 --views ctx:256:224 nuc:64:112 --folds 0
       python -u src/stage2/t62_mslora.py --save ms_a0obj --obj_from ms_a0 --views ctx:224:224 --neg_ratio 1 --obj_mlp --steps 1000 --folds 0
       python -u src/stage2/t62_mslora.py --save ms_a1 --predict --pred_name MS_a1 --splits val test
Thử nhỏ:  --backbone tiny --device cpu --views ctx:64:64 nuc:32:32 --folds 0 --steps 4 --bs 2 --accum 1 --eval_every 2 --limit_images 6
Kết quả: <RIVA3_WORK>/<--save>/fold{f}.pt, <RIVA3_OUT>/t62_mslora/<--save>_{history,oof}.csv
"""
import argparse
import json
import os
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from tqdm import tqdm

from config import WORK, OUT, N_FOLDS, SEED, CLASSES, ORD_TARGET, load_annotations, load_image, to_geom
from features import MEAN, STD
from geom import extract_patches, dihedral_tensor
from t18_match_nodes import assign_folds, slide_of
from t34_e2e_lora import lora_backbone, lora_state, reset_lora, AMP_DT

# CẤU HÌNH CHUNG: số lớp, thư mục, các cặp lớp hay nhầm.
N_CLS = len(CLASSES)
PRED_DIR = WORK / "stage4"                       # nơi ghi file dự đoán pred_<tên>.csv
UPOOL = None
RAW_DIR = WORK / "raw_imgs"
RES = OUT / "t62_mslora"
ID = {c: i for i, c in enumerate(CLASSES)}
TOP, LOW, HIGH = [ID["NILM"], ID["ENDO"], ID["INFL"]], [ID["ASCUS"], ID["LSIL"]], [ID["HSIL"], ID["ASCH"], ID["SCC"]]
N_HIER = 4 + 2 + len(LOW) + len(HIGH)                                   # nút 1 (4) · thấp / cao (2) · lá thấp · lá cao
PAIRS = {(ID[a], ID[b]) for a, b in (("HSIL", "ASCH"), ("HSIL", "SCC"), ("ASCH", "SCC"), ("INFL", "NILM"), ("INFL", "LSIL"))}
PAIRS |= {(b, a) for a, b in PAIRS}
NBR = {"ASCUS": ["NILM", "LSIL"], "ASCH": ["HSIL", "NILM"], "HSIL": ["ASCH", "SCC"], "SCC": ["HSIL"], "LSIL": ["ASCUS"]}


# Làm mềm nhãn: chia một ít xác suất cho lớp gần giống.
def smooth_matrix(eps):
    """(8, 8) mỗi hàng = phân bố nhãn mục tiêu của lớp GT: (1 - eps) cho chính nó + eps chia đều cho lớp lân cận (NBR)."""
    S = np.eye(N_CLS, dtype=np.float32)
    for c, nb in NBR.items():
        if eps > 0:
            S[ID[c], ID[c]] = 1 - eps
            S[ID[c], [ID[n] for n in nb]] = eps / len(nb)
    return S


# Đổi chuỗi 'tên:cỡ_cắt:cỡ_vào' thành danh sách góc nhìn.
def parse_views(vs):
    out = []
    for v in vs:
        name, px, inp = v.split(":")
        out.append((name, int(px), int(inp)))
    return out


# Đọc ảnh gốc, lưu đệm dạng .npy cho nhanh.
def raw_image(name):
    p = RAW_DIR / (name + ".npy")
    if p.exists():
        return np.load(p, mmap_mode="r")
    img = load_image(name); np.save(p, img)
    return img


SHIFT = [0.0, 1.0, (1, 3, 6, 7)]                                           # v5': --shift_px R, --shift_rare M, lớp hiếm (ENDO, ASCUS, ASCH, SCC) — dịch tâm crop GT khi train
NBRM = [0.0, 2]                                                            # M4 --nbr_mask BETA --nbr_dilate D (đặt trong train / đọc từ checkpoint khi predict)
PAIR = [0.0, 0.5, 0.7]                                                     # T158 --pair_con W, --pair_pos (xác suất cặp dương), --pair_nb (cặp âm: tỉ lệ lấy nhân hàng xóm thay vì điểm ngoài nhân)


PAIR_MASK = ["nuclick"]                                                    # T158 --pair_mask: nguồn "vùng nhân đúng" tại điểm GT
_NCK = {}


# Mask NuClick của điểm nhãn gần nhất.
def nuclick_own(name, xy):
    """Mask NuClick (t158_nuclick_masks.py) của điểm GT gần xy nhất (≤ 1 px): (x0, y0, s, m 128x128) hoặc None."""
    if name not in _NCK:
        p = WORK / "t158_nuclick" / f"{name}.npz"
        _NCK[name] = dict(np.load(p)) if p.exists() else None
        if len(_NCK) > 64:
            _NCK.pop(next(iter(_NCK)))
    d = _NCK[name]
    if d is None or not len(d["gxy"]):
        return None
    j = int(np.argmin(np.hypot(*(d["gxy"] - np.asarray(xy, np.float32)).T)))
    if np.hypot(*(d["gxy"][j] - xy)) > 1.0 or not d["m"][j].any():
        return None
    return float(d["org"][j][0]), float(d["org"][j][1]), float(d["s"]), d["m"][j]


# Tạo điểm lệch giống detector để học cặp (thí nghiệm, bản cuối không dùng).
def pick_partner(lab, xy, rng, own=None):
    """T158 (contrastive ý thầy, cách B): điểm 'kiểu DETR' p ghép với điểm GT q.
    Vùng nhân ĐÚNG: own = mask NuClick tại q (point prompt, mặc định) — nếu None thì instance CellposeSAM chứa q (hoặc gần nhất trong 6 px).
    Dương (1): p = pixel ngẫu nhiên TRONG nhân đúng, cách q >= 3 px. Âm (0): p trên NHÂN KHÁC (instance CellposeSAM ≤ 60 px, phần nằm ngoài
    nhân đúng) hoặc NGOÀI mọi nhân, cách q 12–40 px. Trả (p_xy hình học, nhãn) hoặc (None, -1)."""
    H, W = lab.shape; x, y = float(xy[0]), float(xy[1]); ix, iy = min(max(int(x), 0), W - 1), min(max(int(y), 0), H - 1)
    y0, y1, x0, x1 = max(iy - 60, 0), min(iy + 61, H), max(ix - 60, 0), min(ix + 61, W); win = np.asarray(lab[y0:y1, x0:x1])
    cy, cx = iy - y0, ix - x0; gy, gx = np.mgrid[0:win.shape[0], 0:win.shape[1]]; d = np.hypot(gy - cy, gx - cx)
    if own is not None:                                                    # mask NuClick (cửa sổ thu phóng s) -> lưới pixel ảnh gốc của win
        ox, oy, s, m = own; u = ((x0 + gx + 0.5 - ox) * s).astype(int); v = ((y0 + gy + 0.5 - oy) * s).astype(int)
        ok = (u >= 0) & (u < m.shape[1]) & (v >= 0) & (v < m.shape[0]); mine = np.zeros(win.shape, bool); mine[ok] = m[v[ok], u[ok]]
    else:
        cid = int(win[cy, cx])
        if cid == 0:
            w6 = win[max(cy - 6, 0):cy + 7, max(cx - 6, 0):cx + 7]
            if (w6 > 0).any():
                yy, xx = np.nonzero(w6); k = np.argmin((yy + max(cy - 6, 0) - cy) ** 2 + (xx + max(cx - 6, 0) - cx) ** 2); cid = int(w6[yy[k], xx[k]])
        mine = (win == cid) if cid else np.zeros(win.shape, bool)

    def at(mm):
        yy, xx = np.nonzero(mm)
        if not len(yy):
            return None
        k = rng.integers(len(yy)); return np.array([x0 + xx[k] + rng.uniform(0.1, 0.9), y0 + yy[k] + rng.uniform(0.1, 0.9)])
    if mine.any() and rng.random() < PAIR[1]:
        p = at(mine & (d >= 3)) if (mine & (d >= 3)).any() else at(mine)
        return (p, 1) if p is not None else (None, -1)
    others = (win > 0) & ~mine
    if others.any() and rng.random() < PAIR[2]:
        ids, cnt = np.unique(win[others], return_counts=True); tot = np.bincount(win.ravel())[ids]
        ids = ids[(cnt >= 0.8 * tot) & (cnt >= 20)]                        # nhân khác thật sự: ≥ 80 % diện tích nằm ngoài nhân đúng
        if len(ids):
            p = at((win == rng.choice(ids)) & ~mine)
            if p is not None:
                return p, 0
    p = at((win == 0) & ~mine & (d >= 12) & (d <= 40))
    return (p, 0) if p is not None else (None, -1)


# Đọc mask nhân, lưu đệm.
def mask_image(name):
    """Mask instance nhân CellposeSAM (H, W) int, cache .npy cạnh raw_imgs; không có mask -> toàn 0."""
    p = RAW_DIR / (name + "_lab.npy")
    if p.exists():
        return np.load(p, mmap_mode="r")
    from config import load_mask
    m = load_mask(name); m = np.zeros((1024, 1024), np.int32) if m is None else m.astype(np.int32); np.save(p, m)
    return m


# Đánh dấu các nhân hàng xóm, để có thể che đi.
def other_nuclei(lab, xy, px, dil):
    """(N, 1, px, px) float: 1 ở pixel thuộc nhân KHÁC nhân trung tâm (giãn dil px), 0 nơi khác. Nhân trung tâm = instance tại tâm
    (hoặc instance gần nhất trong 6 px); không có -> mọi nhân trong crop đều là 'khác' trừ vùng 6 px quanh tâm."""
    from scipy.ndimage import binary_dilation
    H, W = lab.shape; out = np.zeros((len(xy), 1, px, px), np.float32); h = px // 2
    for n, (x, y) in enumerate(xy):
        ix, iy = int(np.floor(x)), int(np.floor(y)); x0, y0 = ix - h, iy - h
        c = np.zeros((px, px), np.int32); sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + px, W), min(y0 + px, H)
        if sx1 > sx0 and sy1 > sy0:
            c[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = lab[sy0:sy1, sx0:sx1]
        w = c[h - 6:h + 7, h - 6:h + 7]; cid = c[h, h]
        if cid == 0 and (w > 0).any():
            yy, xx = np.nonzero(w); k = np.argmin((yy - 6) ** 2 + (xx - 6) ** 2); cid = w[yy[k], xx[k]]
        o = (c > 0) & (c != cid)
        if dil:
            o = binary_dilation(o, iterations=int(dil)) & ~((c == cid) & (cid > 0))
        out[n, 0] = o
    return torch.from_numpy(out)


# Mặt nạ tròn làm mờ vùng xa tâm.
def fade_mask(px, inp, r, soft):
    """(1, 1, inp, inp): 1 trong vòng tròn bán kính r px (đơn vị crop gốc) quanh tâm, mờ dần ra 0 với độ rộng soft px."""
    t = (torch.arange(inp, dtype=torch.float32) + 0.5) * px / inp - px / 2
    d = torch.sqrt(t[None, :] ** 2 + t[:, None] ** 2)
    return torch.sigmoid((r - d) / max(soft, 1e-3))[None, None]


_RGB2XYZ = [[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]]
_WHITE = [0.95047, 1.0, 1.08883]


# Đổi màu giữa RGB và LAB, dùng khi đổi kiểu nhuộm.
def rgb2lab_t(x):
    """x (..., 3) sRGB [0, 1] -> CIELAB (D65), bằng torch cho nhanh trong worker."""
    x = x.clamp(0, 1); lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    xyz = lin @ torch.tensor(_RGB2XYZ, dtype=x.dtype).T / torch.tensor(_WHITE, dtype=x.dtype)
    f = torch.where(xyz > 0.008856, xyz.clamp(min=1e-9) ** (1 / 3), 7.787 * xyz + 16 / 116)
    return torch.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lab2rgb_t(lab):
    fy = (lab[..., 0] + 16) / 116; f = torch.stack([lab[..., 1] / 500 + fy, fy, fy - lab[..., 2] / 200], -1)
    xyz = torch.where(f > 0.2069, f ** 3, (f - 16 / 116) / 7.787) * torch.tensor(_WHITE, dtype=lab.dtype)
    lin = (xyz @ torch.linalg.inv(torch.tensor(_RGB2XYZ, dtype=lab.dtype)).T).clamp(0, 1)
    return torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin.clamp(min=1e-9) ** (1 / 2.4) - 0.055).clamp(0, 1)


# Thống kê màu nhuộm của từng slide.
def slide_lab_stats(names, by_image=False):
    """Thống kê nhuộm từng SLIDE (hoặc từng ẢNH nếu by_image): trung bình + độ lệch chuẩn LAB của pixel mô (không phải nền trắng), cache WORK/t62_stain/."""
    f = WORK / "t62_stain" / ("image_lab.csv" if by_image else "slide_lab.csv"); f.parent.mkdir(parents=True, exist_ok=True)
    key = (lambda n: n) if by_image else slide_of
    have = pd.read_csv(f, index_col=0) if f.exists() else pd.DataFrame()
    todo = sorted({key(n) for n in names} - set(have.index))
    if todo:
        rows = {}
        for sl in tqdm(todo, desc="thống kê nhuộm theo slide", leave=False):
            px = []
            for n in sorted(set(names)):
                if key(n) != sl:
                    continue
                a = torch.from_numpy(np.asarray(raw_image(n))[::4, ::4].copy()).float().reshape(-1, 3) / 255
                px.append(a[a.mean(1) < 215 / 255])
            lab = rgb2lab_t(torch.cat(px))
            rows[sl] = [float(v) for v in lab.mean(0)] + [float(v) for v in lab.std(0)]
        add = pd.DataFrame.from_dict(rows, orient="index", columns=["L", "A", "B", "sL", "sA", "sB"])
        have = pd.concat([have, add]); have.to_csv(f, float_format="%.4f")
    return have


# Đổi màu một crop sang kiểu nhuộm của slide khác (tăng cường dữ liệu).
def stain_transfer(x, src, tgt, keep_l=False):
    """Reinhard: x (N, 3, H, W) [0, 1]; src, tgt = 6 số (mean LAB, std LAB). src = thống kê CẢ SLIDE nguồn (không phải của crop)
    -> giữ nguyên khác biệt màu GIỮA các tế bào trong một slide, chỉ đổi 'kiểu nhuộm' chung. src = None (RandStainNA): thống kê của CHÍNH crop, pixel mô.
    keep_l: giữ nguyên kênh sáng L (chỉ đổi 2 kênh màu a, b) -> không làm cháy sáng / mờ nhân. Nền trắng giữ nguyên (mask mềm)."""
    v = x.permute(0, 2, 3, 1); lab = rgb2lab_t(v); tgt = torch.as_tensor(tgt, dtype=x.dtype)
    if src is None:
        w = v.mean(-1) < 215 / 255
        if w.sum() < 50:
            return x
        src = torch.cat([lab[w].mean(0), lab[w].std(0)])
    src = torch.as_tensor(src, dtype=x.dtype)
    if keep_l:
        tgt = tgt.clone(); tgt[0], tgt[3] = src[0], src[3]
    out = lab2rgb_t((lab - src[:3]) / src[3:].clamp(min=1e-3) * tgt[3:] + tgt[:3])
    m = ((235 / 255 - v.mean(-1, keepdim=True)) / (30 / 255)).clamp(0, 1)
    return (m * out + (1 - m) * v).permute(0, 3, 1, 2)


# KHỐI CẮT ẢNH: cắt quanh nhân, lật/xoay và chỉnh màu giống nhau cho mọi góc nhìn.
def make_views(img, xy, views, k=0, jit=None, fade=None, stain=None, lab=None):
    """img uint8 (H, W, 3); xy (N, 2) toạ độ hình học -> list theo góc nhìn: (N, 3, đầu_vào, đầu_vào) trong [0, 1].
    Lật / xoay k và jitter màu (b, c, s) giống nhau cho mọi góc nhìn."""
    out = []
    for _, px, inp in views:
        p, _ = extract_patches(img, xy, px, fill=255.0)
        if k:
            p = dihedral_tensor(p, k)
        x = F.interpolate(p / 255.0, size=(inp, inp), mode="bilinear", antialias=True, align_corners=False)
        if stain is not None:                                              # đổi sang kiểu nhuộm của slide khác (--stain_p), trước jitter
            x = stain_transfer(x, *stain)
        if jit is not None:
            b, c, s = jit[:3]
            h = jit[3] if len(jit) > 3 else 0.0
            x = x * b
            x = (x - x.mean((1, 2, 3), keepdim=True)) * c + x.mean((1, 2, 3), keepdim=True)
            if h:                                                          # xoay sắc độ quanh trục xám (Rodrigues), giữ độ sáng
                u = torch.ones(3) / math.sqrt(3); ch, sh = math.cos(h), math.sin(h)
                K = torch.tensor([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
                M = (ch * torch.eye(3) + sh * K + (1 - ch) * torch.outer(u, u)).to(x)
                x = torch.einsum("ij,njhw->nihw", M, x)
            g = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
            x = g + (x - g) * s                                            # s = 0 -> ảnh xám (lặp 3 kênh)
        if lab is not None and NBRM[0] > 0:                                # M4: che mềm NHÂN HÀNG XÓM (mask CellposeSAM) -> pha về màu nền trung bình của crop
            o = other_nuclei(lab, np.asarray(xy, np.float64).reshape(-1, 2), px, NBRM[1])
            if k:
                o = dihedral_tensor(o, k)
            o = F.interpolate(o, size=(inp, inp), mode="bilinear", antialias=True, align_corners=False).to(x) * NBRM[0]
            bgc = (x * (1 - o)).sum((2, 3), keepdim=True) / (1 - o).sum((2, 3), keepdim=True).clamp(min=1.0)
            x = x * (1 - o) + bgc * o
        if fade is not None:                                               # che ngữ cảnh: ngoài bán kính r -> pha dần về nền trắng
            r, soft, beta = fade
            m = 1 - beta * (1 - fade_mask(px, inp, r, soft))
            x = x * m + (1 - m)
        out.append(x.clamp(0, 1))
    return out


# KHỐI DỮ LIỆU
# ---------------- dữ liệu ----------------
# Lập bảng mẫu: nhãn thật là mẫu dương, điểm cách xa mọi nhãn là mẫu nền.
def build_table(a):
    """Mẫu dương = mọi điểm GT (train + val, toạ độ hình học); mẫu âm = detection nền thật (cách mọi GT > far_px), lấy ∝ det_score."""
    ann = load_annotations().reset_index(drop=True)
    fold_of = assign_folds(ann)
    if a.trainval:                                                         # ảnh val cũng vào 5 fold (theo slide) -> được train
        from sklearn.model_selection import StratifiedGroupKFold
        va = ann[ann.split == "val"].reset_index(drop=True)
        skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        for f, (_, te) in enumerate(skf.split(va, va.class_name, groups=va.image_filename.map(slide_of))):
            for name in va.image_filename.iloc[te].unique():
                fold_of[name] = f
        print(f"--trainval: {va.image_filename.nunique()} ảnh val chia vào {N_FOLDS} fold theo slide")
    xy = to_geom(ann[["x", "y"]].to_numpy())
    pos = pd.DataFrame(dict(gid=np.arange(len(ann)), image_filename=ann.image_filename, x=xy[:, 0], y=xy[:, 1],
                            label=ann["class"].astype(int), fold=ann.image_filename.map(fold_of).astype(int), det_score=1.0, q=1.0))
    if a.neg_ratio <= 0:
        return pos
    nodes = pd.read_csv(WORK / a.nodes)
    det = nodes[(nodes.source == "det") & nodes.image_filename.isin(set(pos.image_filename))].reset_index(drop=True)
    near, nid = np.full(len(det), np.inf), np.zeros(len(det), np.int64)
    gxy = {f: g[["x", "y"]].to_numpy() for f, g in pos.groupby("image_filename")}
    gix = pos.groupby("image_filename").indices
    for f, idx in det.groupby("image_filename").indices.items():
        near[idx], j = cKDTree(gxy[f]).query(det[["x", "y"]].to_numpy()[idx])
        nid[idx] = gix[f][j]
    pool = det[near > a.far_px]
    n = min(len(pool), int(round(a.neg_ratio * len(pos))))
    w = pool.det_score.clip(lower=1e-4).to_numpy(); w = w / w.sum()
    neg = pool.iloc[np.random.default_rng(SEED).choice(len(pool), n, replace=False, p=w)]
    neg = pd.DataFrame(dict(gid=-1, image_filename=neg.image_filename, x=neg.x, y=neg.y, label=-1,
                            fold=neg.image_filename.map(fold_of).astype(int), det_score=neg.det_score, q=0.0))
    print(f"mẫu âm: {len(neg)} / {len(pool)} detection nền thật (> {a.far_px:g} px; det_score trung vị {neg.det_score.median():.3f})")
    parts = [pos, neg]
    if a.bg:                                                               # detection thật gần GT: nhãn mềm theo IoU box 100 px
        m = near <= a.pos_px
        d, g = det[m], pos.iloc[nid[m]]
        q = box_iou(d.x.to_numpy() - g.x.to_numpy(), d.y.to_numpy() - g.y.to_numpy())
        parts.append(pd.DataFrame(dict(gid=-2, image_filename=d.image_filename.to_numpy(), x=d.x.to_numpy(), y=d.y.to_numpy(),
                                       label=g.label.to_numpy(), fold=g.fold.to_numpy(), det_score=d.det_score.to_numpy(), q=q)))
        print(f"mẫu dương mềm: {m.sum()} detection <= {a.pos_px:g} px quanh GT (IoU trung vị {np.median(q):.3f}, p10 {np.quantile(q, .1):.3f})")
    return pd.concat(parts, ignore_index=True)


# Độ chồng khít của hai khung, dùng làm nhãn mềm.
def box_iou(dx, dy, box=100.0):
    """IoU của 2 box vuông cạnh box lệch nhau (dx, dy) — đúng phép so của bộ chấm (box cố định 100 px)."""
    inter = np.clip(box - np.abs(dx), 0, None) * np.clip(box - np.abs(dy), 0, None)
    return inter / (2 * box * box - inter)


# Một mẫu train = crop quanh một điểm cùng nhãn của nó.
class CellSet(torch.utils.data.Dataset):
    def __init__(self, tab, views, train, jitter, gray_p=0.0, hue=0.0, ctx_drop=0.0, stain_p=0.0, stain_stats=None, stain_mode="slide", keep_l=False, tut=None):
        self.tut = tut                                                     # CONCH gia sư: (n, A) mục tiêu thuộc tính, NaN = không có
        self.names, self.xy, self.y = tab.image_filename.to_numpy(), tab[["x", "y"]].to_numpy(np.float64), tab.label.to_numpy(np.int64)
        self.q = (tab.q if "q" in tab else pd.Series(1.0, index=tab.index)).to_numpy(np.float32)
        self.views, self.train, self.jitter, self.gray_p, self.hue, self.ctx_drop = views, train, jitter, gray_p, hue, ctx_drop
        self.stain_p, self.stats, self.stain_mode, self.keep_l = stain_p, stain_stats, stain_mode, keep_l

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        k, jit = 0, None
        if self.train:
            k = int(np.random.randint(8))
            if self.jitter or self.gray_p or self.hue:
                b, c, sat = np.random.uniform(1 - self.jitter, 1 + self.jitter, 3)
                if np.random.rand() < self.gray_p:                         # chống lối tắt màu (xanh = INFL): đôi khi chỉ còn hình + kết cấu
                    sat = 0.0
                jit = (b, c, sat, float(np.random.uniform(-self.hue, self.hue)) if self.hue else 0.0)
        fade = None
        if self.train and self.ctx_drop and np.random.rand() < self.ctx_drop:   # context dropout: che ngữ cảnh ngẫu nhiên
            fade = (float(np.random.uniform(50, 90)), 8.0, float(np.random.uniform(0.5, 1.0)))
        stain = None
        if self.train and self.stain_p and np.random.rand() < self.stain_p:    # slide đích ngẫu nhiên trong các slide TRAIN của fold; lam: mức đổi
            if self.stain_mode == "randstainna":                          # RandStainNA (Shen 2022): đích ~ Gauss độc lập theo kênh, fit trên thống kê TỪNG ẢNH train
                tgt = np.random.normal(self.stats.mean(0).to_numpy(np.float32), self.stats.std(0).to_numpy(np.float32)).astype(np.float32)
                tgt[3:] = np.clip(tgt[3:], 1.0, None)
                stain = (None, tgt, self.keep_l)
            else:
                src = self.stats.loc[slide_of(self.names[i])].to_numpy(np.float32)
                tgt = self.stats.iloc[np.random.randint(len(self.stats))].to_numpy(np.float32)
                stain = (src, src + float(np.random.uniform(0, 1)) * (tgt - src))
        xy = self.xy[i:i + 1]
        if self.train and SHIFT[0] > 0 and self.y[i] >= 0 and self.q[i] >= 0.999:   # v5': chỉ điểm GT (q = 1) -> dịch ngẫu nhiên đều trong đĩa bán kính R (lớp hiếm x M)
            r = SHIFT[0] * (SHIFT[1] if self.y[i] in SHIFT[2] else 1.0) * math.sqrt(np.random.rand()); t = np.random.uniform(0, 2 * math.pi)
            xy = xy + np.array([[r * math.cos(t), r * math.sin(t)]])
        xs = make_views(raw_image(self.names[i]), xy, self.views, k, jit, fade, stain, mask_image(self.names[i]) if NBRM[0] > 0 else None)
        if self.train and PAIR[0] > 0:                                     # T158: crop thứ 2 tại điểm 'kiểu DETR' p, CÙNG phép lật / màu -> cặp chỉ khác VỊ TRÍ
            pl, xp = -1, None
            if self.y[i] >= 0 and self.q[i] >= 0.999:
                own = nuclick_own(self.names[i], self.xy[i]) if PAIR_MASK[0] == "nuclick" else None
                p, pl = pick_partner(mask_image(self.names[i]), self.xy[i], np.random.default_rng(), own)
                if p is not None:
                    xp = make_views(raw_image(self.names[i]), p[None], self.views, k, jit, fade, stain, None)
            xp = xp or [torch.zeros_like(x) for x in xs]
            return [x[0] for x in xs] + [x[0] for x in xp] + [int(pl), self.y[i], self.q[i]]
        if self.tut is not None:
            return [x[0] for x in xs] + [torch.from_numpy(self.tut[i]), self.y[i], self.q[i]]
        return [x[0] for x in xs] + [self.y[i], self.q[i]]


# Chọn mẫu cân bằng giữa các lớp, lớp nền chiếm một tỉ lệ cố định.
class Sampler(torch.utils.data.Sampler):
    """Chọn lớp: 8 lớp dương đều nhau, lớp âm (-1) với xác suất neg_frac; trong lớp chọn theo trọng số mẫu (cặp nhầm x hard_mult)."""

    def __init__(self, y, w, n, seed, neg_frac):
        self.cls = [c for c in np.unique(y)]
        self.idx = {c: np.flatnonzero(y == c) for c in self.cls}
        self.p = {c: w[self.idx[c]] / w[self.idx[c]].sum() for c in self.cls}
        pos = [c for c in self.cls if c >= 0]
        self.pc = np.array([(neg_frac if c < 0 else (1 - neg_frac * (-1 in self.cls)) / len(pos)) for c in self.cls])
        self.n, self.rng = n, np.random.default_rng(seed)

    def __len__(self):
        return self.n

    def __iter__(self):
        for c in self.rng.choice(len(self.cls), size=self.n, p=self.pc / self.pc.sum()):
            c = self.cls[c]
            yield int(self.rng.choice(self.idx[c], p=self.p[c]))


# HỌC BÁN GIÁM SÁT (thí nghiệm, bản cuối không dùng).
# ---------------- bán giám sát thầy–trò (--semi) ----------------
def unlabeled_pool(a, tab):
    """Tế bào KHÔNG nhãn = detection thật trên ảnh TRAIN cách mọi GT > far_px (cùng tập 'nền' của v5) -> nhãn giả chỉ học 'LỚP NÀO', không đụng p_tb."""
    nodes = pd.read_csv(WORK / a.nodes); ok = set(tab[tab.fold >= 0].image_filename)
    det = nodes[(nodes.source == "det") & nodes.image_filename.isin(ok)].reset_index(drop=True)
    gxy = {f: g[["x", "y"]].to_numpy() for f, g in tab[tab.gid >= 0].groupby("image_filename")}; near = np.full(len(det), np.inf)
    for f, idx in det.groupby("image_filename").indices.items():
        if f in gxy:
            near[idx] = cKDTree(gxy[f]).query(det[["x", "y"]].to_numpy()[idx])[0]
    fold_of = tab.drop_duplicates("image_filename").set_index("image_filename").fold
    u = det[near > a.far_px]
    return pd.DataFrame(dict(image_filename=u.image_filename.to_numpy(), x=u.x.to_numpy(), y=u.y.to_numpy(), det_score=u.det_score.to_numpy(),
                             fold=u.image_filename.map(fold_of).astype(int).to_numpy()))


class UnlabSet(torch.utils.data.Dataset):
    """Trả (bản YẾU cho thầy: chỉ lật / xoay) + (bản MẠNH cho trò: lật / xoay khác + màu / tương phản / sắc độ mạnh, đôi khi xám)."""

    def __init__(self, u, views, strong):
        self.names, self.xy, self.views, self.strong = u.image_filename.to_numpy(), u[["x", "y"]].to_numpy(np.float64), views, strong

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        img, xy, s = raw_image(self.names[i]), self.xy[i:i + 1], self.strong
        w = make_views(img, xy, self.views, int(np.random.randint(8)))
        b, c, sat = np.random.uniform(1 - s, 1 + s, 3); sat = 0.0 if np.random.rand() < 0.2 else sat
        st = make_views(img, xy, self.views, int(np.random.randint(8)), (b, c, sat, float(np.random.uniform(-s / 4, s / 4))))
        return [x[0] for x in w] + [x[0] for x in st]


class SemiTeacher:
    """Thầy = trung bình trượt (EMA) của các tham số HỌC ĐƯỢC của trò (LoRA + head); backbone đóng băng dùng chung -> không tốn thêm VRAM.
    Nhãn giả 8 lớp có điều kiện p(c | là tế bào): căn phân bố (DA) về tần suất lớp train + ngưỡng RIÊNG từng lớp kiểu FlexMatch."""

    def __init__(self, model, prior, a):
        self.ps = [p for p in model.parameters() if p.requires_grad]; self.ema = [p.detach().clone() for p in self.ps]
        self.a, self.prior = a, prior; self.hist = torch.ones(N_CLS, device=prior.device) / N_CLS; self.sig = torch.zeros(N_CLS, device=prior.device)
        self.stat = dict(n=0, keep=0, cls=torch.zeros(N_CLS, device=prior.device))

    def _swap(self):
        for p, e in zip(self.ps, self.ema):
            t = p.data.clone(); p.data.copy_(e); e.copy_(t)

    @torch.no_grad()
    def update(self):
        for p, e in zip(self.ps, self.ema):
            e.mul_(self.a.ema).add_(p.data, alpha=1 - self.a.ema)

    @torch.no_grad()
    def pseudo(self, model, xw):
        self._swap(); was = model.training; model.eval()
        with torch.autocast(xw[0].device.type, dtype=AMP_DT, enabled=xw[0].is_cuda and AMP_DT != torch.float32):
            out = model(xw)[0].float()
        model.train(was); self._swap()
        pc = F.softmax(out[:, :N_CLS], 1); ptb = 1 - F.softmax(out, 1)[:, N_CLS] if out.shape[1] > N_CLS else torch.ones(len(out), device=out.device)
        if self.a.da:                                                      # căn phân bố: kéo tỉ lệ lớp nhãn giả về tần suất lớp train (chống 'hút về INFL')
            self.hist = 0.99 * self.hist + 0.01 * pc.mean(0); pc = pc * (self.prior / self.hist.clamp(min=1e-6)); pc = pc / pc.sum(1, keepdim=True)
        conf, lab = pc.max(1)
        self.sig = 0.99 * self.sig + 0.01 * torch.bincount(lab[conf > self.a.tau], minlength=N_CLS).float()
        beta = self.sig / self.sig.max().clamp(min=1e-6); tau_c = self.a.tau * beta / (2 - beta) if self.a.flex else torch.full_like(beta, self.a.tau)
        keep = (conf >= tau_c[lab].clamp(min=self.a.tau_min)) & (ptb >= self.a.pt_min)
        self.stat["n"] += len(lab); self.stat["keep"] += int(keep.sum()); self.stat["cls"] += torch.bincount(lab[keep], minlength=N_CLS).float()
        return lab, keep

    def report(self):
        n = max(self.stat["n"], 1); c = self.stat["cls"]; s = f"nhãn giả giữ {self.stat['keep'] / n:.1%} ({self.stat['keep']}/{self.stat['n']}) | lớp: " + " ".join(f"{CLASSES[i]} {int(c[i])}" for i in range(N_CLS))
        self.stat = dict(n=0, keep=0, cls=torch.zeros(N_CLS, device=self.prior.device)); return s



# Trọng số lớp: lớp hiếm được coi trọng hơn.
def class_weights(labels, power, n=N_CLS):
    cnt = np.bincount(labels, minlength=n).astype(np.float64) + 1
    w = (cnt / cnt.mean()) ** (-power)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


# KHỐI MÔ HÌNH
# ---------------- mô hình ----------------
# Mô hình v5: UNI2-h + LoRA cho đặc trưng z, sau đó một lớp phân loại 9 lớp.
class MSLoRA(nn.Module):
    def __init__(self, bb, n_views, hier, obj, obj_mlp=False, bg=False, proj_dim=0):
        super().__init__()
        D = bb.num_features
        self.proj = nn.Sequential(nn.Linear(D * n_views, 512), nn.GELU(), nn.Linear(512, proj_dim)) if proj_dim else None   # head chiếu SupCon
        self.bb, self.hier, self.bg = bb, hier, bg
        self.scale = nn.Parameter(torch.zeros(n_views, D))                 # scale embedding (0 lúc đầu = UNI2-h gốc)
        self.norm = nn.LayerNorm(D * n_views)
        self.cls = nn.Linear(D * n_views, N_HIER if hier else N_CLS + bg)
        self.ord = nn.Linear(D * n_views, 1)
        self.obj = None
        if obj:
            self.obj = nn.Sequential(nn.Linear(D * n_views, 256), nn.GELU(), nn.Linear(256, 1)) if obj_mlp else nn.Linear(D * n_views, 1)

    def encode(self, xs):
        m, seqs, starts, n = self.bb, [], [], 0
        dt = m.patch_embed.proj.weight.dtype
        for v, x in enumerate(xs):
            t = m._pos_embed(m.patch_embed(((x - MEAN.to(x)) / STD.to(x)).to(dt)))   # CLS + register + patch (pos. nội suy riêng)
            seqs.append(t + self.scale[v].to(t.dtype)); starts.append(n); n += t.shape[1]
        t = m.norm(m.blocks(m.norm_pre(m.patch_drop(torch.cat(seqs, 1)))))
        return torch.cat([t[:, s] for s in starts], 1).float()

    def forward(self, xs):
        z = self.norm(self.encode(xs))
        self.last_z = z                                                    # cho loss SupCon (giữ đồ thị gradient)
        return self.cls(z), self.ord(z).squeeze(-1), (self.obj(z).squeeze(-1) if self.obj is not None else None)

    def head_state(self):
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if not k.startswith("bb.")}


# Đổi đầu ra của mô hình thành log xác suất từng lớp.
def leaf_logp(out, hier, bg=False):
    """-> log p(lớp) (B, 8); với bg: log xác suất CHUNG p(lớp, là tế bào) (8 cột đầu của softmax 9 lớp, tổng = 1 - p_nền)."""
    if not hier:
        return F.log_softmax(out.float(), 1)[:, :N_CLS]
    out = out.float()
    l1, l2 = F.log_softmax(out[:, :4], 1), F.log_softmax(out[:, 4:6], 1)
    ll, lh = F.log_softmax(out[:, 6:6 + len(LOW)], 1), F.log_softmax(out[:, 6 + len(LOW):], 1)
    lp = out.new_empty(len(out), N_CLS)
    lp[:, TOP] = l1[:, :3]
    lp[:, LOW] = l1[:, 3:4] + l2[:, 0:1] + ll
    lp[:, HIGH] = l1[:, 3:4] + l2[:, 1:2] + lh
    return lp


# CÁC HÀM LOSS
HARD_PAIRS = [("HSIL", "ASCH"), ("HSIL", "SCC"), ("ASCH", "SCC"), ("NILM", "INFL"), ("INFL", "LSIL"), ("ASCUS", "LSIL"),
              ("ASCUS", "NILM"), ("ENDO", "SCC"), ("ENDO", "HSIL"), ("LSIL", "HSIL")]


# Phạt nặng hơn ở các cặp lớp hay nhầm.
def hard_neg_matrix(beta):
    """(9, 9) trọng số cặp âm: beta cho cặp lớp hay nhầm (t66 / t72), 1 cho phần còn lại; chỉ số 8 = nền."""
    W = torch.ones(N_CLS + 1, N_CLS + 1)
    for u, v in HARD_PAIRS:
        i, j = CLASSES.index(u), CLASSES.index(v); W[i, j] = W[j, i] = beta
    return W


# SupCon: kéo đặc trưng cùng lớp lại gần, đẩy khác lớp ra xa.
def supcon_queue(zp, lab, Qz, Ql, t, Wn):
    """Supervised contrastive (Khosla 2020) với hàng đợi bộ nhớ (MoCo / HERO): neo = micro-batch hiện tại (có gradient),
    ứng viên = batch + hàng đợi (đã detach). Cặp âm thuộc cặp lớp khó được nhân trọng số Wn (> 1 = đẩy mạnh hơn)."""
    allz, alll = torch.cat([zp, Qz]), torch.cat([lab, Ql])
    sim = zp @ allz.T / t
    B = len(zp); self_m = torch.zeros_like(sim, dtype=torch.bool); self_m[torch.arange(B), torch.arange(B)] = True
    pos = (lab[:, None] == alll[None]) & ~self_m
    w = torch.where(pos, torch.ones_like(sim), Wn.to(sim.device)[lab][:, alll]).masked_fill(self_m, 0.0)
    logden = torch.logsumexp(sim + torch.log(w.clamp(min=1e-12)), 1, keepdim=True)
    has = pos.any(1)
    if not has.any():
        return sim.sum() * 0.0
    return -(((sim - logden) * pos).sum(1)[has] / pos.sum(1)[has]).mean()


# Nhãn MỀM theo Bethesda cho SupCon mềm: ASCUS / ASCH là phạm trù "nằm giữa" -> chia một phần sang lớp lân cận
SOFT_LABELS = {"INFL": {"INFL": 0.9, "NILM": 0.1}, "ASCUS": {"ASCUS": 0.6, "INFL": 0.2, "LSIL": 0.2}, "ASCH": {"ASCH": 0.6, "HSIL": 0.3, "INFL": 0.1}}


# Độ giống nhau giữa các nhãn theo thang Bethesda.
def soft_label_sim():
    """(9, 9) độ giống nhãn = cosine của vector nhãn mềm (chỉ số 8 = nền, one-hot). Ví dụ ASCUS~LSIL .30, ASCH~HSIL .45, ASCUS~HSIL 0."""
    S = torch.eye(N_CLS + 1)
    for c, d in SOFT_LABELS.items():
        S[ID[c]] = 0
        for k, v in d.items():
            S[ID[c], ID[k]] = v
    S = F.normalize(S, dim=1)
    return S @ S.T


# SupCon bản mềm (thí nghiệm).
def supcon_soft_queue(zp, lab, Qz, Ql, t, M):
    """SupCon MỀM: với mỗi neo i, phân phối mục tiêu trên ứng viên j (batch + hàng đợi, trừ chính nó) tỉ lệ với độ giống nhãn M[y_i, y_j];
    loss = cross-entropy giữa phân phối đó và softmax(cos(z_i, z_j) / t). -> khoảng cách trong z phản ánh khoảng cách nhãn Bethesda."""
    allz, alll = torch.cat([zp, Qz]), torch.cat([lab, Ql])
    sim = (zp @ allz.T / t).float()
    B = len(zp); self_m = torch.zeros_like(sim, dtype=torch.bool); self_m[torch.arange(B), torch.arange(B)] = True
    W = M.to(sim.device)[lab][:, alll].masked_fill(self_m, 0.0); tot = W.sum(1); has = tot > 0
    if not has.any():
        return sim.sum() * 0.0
    logp = F.log_softmax(sim.masked_fill(self_m, -1e4), 1)
    return -((W / tot.clamp(min=1e-12)[:, None]) * logp).sum(1)[has].mean()


GROUP_SCHEMES = {"advisor": [["NILM"], ["INFL"], ["ENDO"], ["ASCUS", "LSIL", "ASCH", "HSIL", "SCC"]],   # đề xuất của thầy (LSIL, ENDO: xếp tạm)
                 "lesion": [["NILM", "INFL", "ENDO"], ["ASCUS", "LSIL", "ASCH", "HSIL", "SCC"]]}        # không tổn thương / tổn thương


# Gom lớp thành nhóm.
def group_matrix(scheme):
    """(9, số nhóm + 1): M[c, g] = 1 nếu lớp c thuộc nhóm g; lớp nền (chỉ số 8) là nhóm cuối."""
    gs = GROUP_SCHEMES[scheme]; M = torch.zeros(N_CLS + 1, len(gs) + 1)
    for g, names in enumerate(gs):
        for c in names:
            M[ID[c], g] = 1
    M[N_CLS, len(gs)] = 1
    assert (M.sum(1) == 1).all(), "mỗi lớp phải thuộc đúng 1 nhóm"
    return M


# Loss ở mức nhóm, không thêm head.
def group_loss(out, y, q, cw, M):
    """Thiết kế 1: KHÔNG thêm head. Cộng xác suất 9 lớp của head phẳng theo nhóm rồi CE mềm ở mức nhóm: q · nhóm GT + (1 - q) · nền; cùng trọng số lớp với CE chính."""
    pos = y >= 0; q = q.float(); yc = y.clamp(min=0); M = M.to(out.device)
    lg = torch.log((F.softmax(out.float(), 1) @ M).clamp(min=1e-8))
    gid = M[yc].argmax(1)
    l = -(q * pos * lg.gather(1, gid[:, None])[:, 0] + (1 - q * pos) * lg[:, -1])
    wt = torch.where(pos, cw[yc], torch.ones_like(q))
    return (wt * l).sum() / wt.sum()


# Tổng hợp loss của một batch.
def loss_fn(out, od, ob, y, cw, a, q=None):
    pos = y >= 0
    loss = out.new_zeros(())
    if a.bg:                                                               # CE mềm 9 lớp: q · lớp GT + (1 - q) · nền
        lp = F.log_softmax(out.float(), 1); q = q.float()
        yc = y.clamp(min=0)
        if a.nbr_eps > 0:                                                  # lớp GT -> phân bố lân cận (smooth_matrix), nhân q
            tgt = a.S_nbr.to(lp.device)[yc] * (q * pos)[:, None]
            l = -((tgt * lp[:, :N_CLS]).sum(1) + (1 - q * pos) * lp[:, N_CLS])
        else:
            l = -(q * lp.gather(1, yc[:, None])[:, 0] * pos + (1 - q * pos) * lp[:, N_CLS])
        wt = torch.where(pos, cw[yc], torch.ones_like(q))
        loss = (wt * l).sum() / wt.sum()
        gt = pos & (q >= 1)
        if gt.any():
            loss = loss + a.ord_w * F.binary_cross_entropy_with_logits(od[gt].float(), torch.as_tensor(ORD_TARGET, device=y.device)[y[gt]])
        return loss
    if pos.any() and not a.obj_from:
        lp = leaf_logp(out[pos], a.hier)
        loss = F.nll_loss(lp, y[pos], weight=cw)
        loss = loss + a.ord_w * F.binary_cross_entropy_with_logits(od[pos].float(), torch.as_tensor(ORD_TARGET, device=y.device)[y[pos]])
    if ob is not None:
        loss = loss + a.obj_w * F.binary_cross_entropy_with_logits(ob.float(), pos.float())
    return loss


# KHỐI ĐÁNH GIÁ: chạy mô hình trên tập giữ lại.
@torch.no_grad()
def run_eval(model, loader, dev):
    model.eval(); P, O, Y = [], [], []
    for batch in loader:
        xs, y = [t.to(dev, non_blocking=True) for t in batch[:-2]], batch[-2]
        with torch.autocast(dev.type, dtype=AMP_DT, enabled=dev.type == "cuda" and AMP_DT != torch.float32):
            out, _, ob = model(xs)
        p = leaf_logp(out, model.hier, model.bg).exp().cpu().numpy(); P.append(p)
        O.append(p.sum(1) if model.bg else torch.sigmoid(ob.float()).cpu().numpy() if ob is not None else np.ones(len(y)))
        Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(O), np.concatenate(Y)


# Tính F1, độ chính xác và AUC phân biệt tế bào / nền.
def scores(P, O, Y, G=None):
    """F1 trên điểm GT (G >= 0); AUC p_obj: nếu có mẫu dương mềm (G = -2) thì chỉ trên detection thật (G < 0: gần GT vs nền),
    đúng phân bố lúc suy luận."""
    from sklearn.metrics import f1_score, roc_auc_score
    pos = Y >= 0
    gt = pos & (G >= 0) if G is not None else pos
    f1 = f1_score(Y[gt], P[gt].argmax(1), labels=range(N_CLS), average=None, zero_division=0)
    present = np.isin(np.arange(N_CLS), Y[gt])
    sel = (G < 0) if G is not None and (G == -2).any() else np.ones(len(Y), bool)
    auc = roc_auc_score(pos[sel], O[sel]) if 0 < pos[sel].mean() < 1 and not np.allclose(O, 1) else float("nan")
    return dict(macro_f1=float(f1[present].mean()), acc=float((P[gt].argmax(1) == Y[gt]).mean()), auc_obj=float(auc),
                **{f"F1_{c}": float(x) for c, x in zip(CLASSES, f1)})


# ---------------- train ----------------
# Đích thuộc tính CONCH cho head phụ (thí nghiệm).
def tutor_targets(tab, a):
    """CONCH gia sư: mỗi dòng train -> 39 điểm thuộc tính CONCH (t96_attr.npy) của nút t76/<tutor_save> gần nhất (<= 8 px), chuẩn hoá z; NaN nếu không ghép được.
    Lúc TEST không cần CONCH (chỉ dùng làm nhãn phụ khi train)."""
    D = WORK / "t76" / a.tutor_save; K = pd.read_csv(D / "keepers.csv"); A = np.load(D / "t96_attr.npy").astype(np.float32)
    out = np.full((len(tab), A.shape[1]), np.nan, np.float32); xy = tab[["x", "y"]].to_numpy(np.float64); kxy = K[["x", "y"]].to_numpy(np.float64)
    kby = K.groupby("image_filename").indices
    for f, idx in tab.groupby("image_filename").indices.items():
        if f not in kby:
            continue
        kk = kby[f]; d, j = cKDTree(kxy[kk]).query(xy[idx]); ok = d <= 8; out[idx[ok]] = A[kk[j[ok]]]
    m = ~np.isnan(out[:, 0]); mu, sd = out[m].mean(0), out[m].std(0) + 1e-6; out = (out - mu) / sd
    print(f"--tutor: {m.mean():.1%} dòng train có mục tiêu CONCH ({A.shape[1]} thuộc tính), trọng số {a.tutor_w}", flush=True)
    return out


# KHỐI HUẤN LUYỆN
def train(a, dev):
    # Bước 1: đọc cấu hình, lập bảng mẫu, lưu đệm ảnh.
    views = parse_views(a.views); NBRM[0], NBRM[1] = float(a.nbr_mask), int(a.nbr_dilate)
    SHIFT[0], SHIFT[1] = float(a.shift_px), float(a.shift_rare); PAIR[0], PAIR[1], PAIR[2] = float(a.pair_con), float(a.pair_pos), float(a.pair_nb); PAIR_MASK[0] = a.pair_mask
    if a.pair_con:
        assert not a.tutor and not a.semi, "--pair_con chưa hỗ trợ cùng --tutor / --semi"
        print(f"T158 contrastive cặp điểm (ý thầy): w {a.pair_con} | biên {a.pair_margin} | P(cặp dương) {a.pair_pos} | cặp âm: nhân hàng xóm {a.pair_nb:.0%}, ngoài nhân {1 - a.pair_nb:.0%} | nhân đúng = {'mask NuClick (point prompt) tại điểm GT' if a.pair_mask == 'nuclick' else 'instance CellposeSAM tại điểm GT'}", flush=True)
        if a.pair_mask == "nuclick":
            nf = len(list((WORK / "t158_nuclick").glob("*.npz"))) if (WORK / "t158_nuclick").exists() else 0
            assert nf > 0, "thiếu mask NuClick: chạy src/stage2/t158_nuclick_masks.py --bundle ~/riva/monai_bundles trước"
            print(f"T158: {nf} file mask NuClick tại điểm GT (<WORK>/t158_nuclick)", flush=True)
    if SHIFT[0] > 0:
        print(f"v5': dịch tâm crop GT ngẫu nhiên <= {SHIFT[0]:g} px (lớp hiếm {[CLASSES[c] for c in SHIFT[2]]}: <= {SHIFT[0] * SHIFT[1]:g} px)", flush=True)
    tab = build_table(a)
    if a.limit_images:
        keep = set()
        for f in sorted(tab.fold.unique()):
            keep |= set(sorted(tab[tab.fold == f].image_filename.unique())[:a.limit_images])
        tab = tab[tab.image_filename.isin(keep)].reset_index(drop=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    TUT = tutor_targets(tab, a) if a.tutor else None
    for n in tqdm(sorted(tab.image_filename.unique()), desc="cache ảnh gốc", leave=False):
        if not (RAW_DIR / (n + ".npy")).exists():
            raw_image(n)
    if a.pair_con:                                                         # T158: cache mask CellposeSAM trước (tránh nhiều worker cùng ghi một file)
        nm = sorted(tab[(tab.fold >= 0) & (tab.label >= 0)].image_filename.unique()); miss = 0
        for n in tqdm(nm, desc="cache mask nhân", leave=False):
            miss += int(np.asarray(mask_image(n)).max() == 0)
        print(f"T158: mask CellposeSAM cho {len(nm)} ảnh train ({miss} ảnh không có mask -> chỉ tạo được cặp âm ngoài nhân)", flush=True)
    # Bước 2: tính trọng số lấy mẫu cho từng dòng.
    w = np.ones(len(tab))
    if a.bg:                                                               # mỗi lớp: tổng trọng số mẫu mềm = soft_w x tổng trọng số điểm GT
        for c in range(N_CLS):
            gt_c, soft_c = (tab.label == c) & (tab.gid >= 0), (tab.label == c) & (tab.gid == -2)
            if soft_c.any():
                w[soft_c.to_numpy()] = a.soft_w * gt_c.sum() / soft_c.sum()
    if a.hard_oof:
        oof = pd.concat([pd.read_csv(p) for p in a.hard_oof], ignore_index=True)
        bad = oof[[(int(l), int(p)) in PAIRS for l, p in zip(oof.label, oof.pred)]].gid
        w[tab.gid.isin(set(bad)).to_numpy()] = a.hard_mult
        print(f"cặp nhầm từ {len(a.hard_oof)} file OOF ({len(oof)} tế bào): {int((w > 1).sum())} mẫu x {a.hard_mult}")
    if a.slide_pow != 1.0:                                                 # A: cân bằng theo SLIDE trong mỗi lớp
        sl = tab.image_filename.map(slide_of).to_numpy(); lb = tab.label.to_numpy()
        key = pd.Series(list(zip(lb, sl)))
        cnt = key.map(key.value_counts()).to_numpy().astype(float)
        w = w * cnt ** (a.slide_pow - 1.0)                                 # slide_pow 0: mỗi slide cùng tổng trọng số trong lớp; 1: như cũ
        print(f"--slide_pow {a.slide_pow}: trọng số mẫu chia cho (số mẫu cùng lớp & slide)^{1 - a.slide_pow:g} "
              f"({tab.image_filename.map(slide_of).nunique()} slide)")
    Wn = hard_neg_matrix(a.hard_beta) if a.supcon else None; Ms = soft_label_sim() if a.supcon_soft else None
    if a.group_w:
        assert a.bg and not a.hier, "--group_w cần --bg và head phẳng"
        Gm = group_matrix(a.group_scheme); print(f"--group_w {a.group_w} --group_scheme {a.group_scheme}: {GROUP_SCHEMES[a.group_scheme]} + nền", flush=True)
    global UPOOL
    if a.semi:
        assert a.bg, "--semi cần --bg (head 9 lớp: nhãn giả chỉ học 8 lớp có điều kiện, giữ nguyên cột nền)"
        UPOOL = unlabeled_pool(a, tab)
        if a.limit_images:
            UPOOL = UPOOL[UPOOL.image_filename.isin(set(tab.image_filename))].reset_index(drop=True)
        for n in tqdm(sorted(UPOOL.image_filename.unique()), desc="cache ảnh không nhãn", leave=False):
            if not (RAW_DIR / (n + ".npy")).exists():
                raw_image(n)
    # Bước 3: nạp UNI2-h + LoRA.
    bb = lora_backbone(a.backbone, dev, a.rank, not a.no_ckpt)
    out_dir = WORK / a.save; out_dir.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    hist, oofs = [], []
    mk = lambda ds, **kw: torch.utils.data.DataLoader(ds, num_workers=a.workers, pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0, **kw)
    hold = tab[(tab.fold == -1) & ((tab.label >= 0) | a.bg)]                # val RIVA chính thức: chỉ đo (bg: cả mẫu nền để đo AUC)
    if a.limit_eval:
        hold = hold.sample(min(len(hold), a.limit_eval), random_state=SEED)
    # Bước 4: train lần lượt 5 fold; mỗi fold giữ lại một phần slide để chấm.
    for f in (a.folds or range(N_FOLDS)):
        tr = tab[(tab.fold >= 0) & (tab.fold != f)]
        va = tab[tab.fold == f]
        if a.limit_eval:
            va = pd.concat([va[va.label >= 0].sample(min((va.label >= 0).sum(), a.limit_eval), random_state=SEED),
                            va[va.label < 0].sample(min((va.label < 0).sum(), a.limit_eval // 2), random_state=SEED)])
        reset_lora(bb)
        model = MSLoRA(bb, len(views), a.hier, a.neg_ratio > 0 and not a.bg, a.obj_mlp, a.bg, proj_dim=128 if a.supcon else 0).to(dev)
        if TUT is not None:                                                # head phụ đoán thuộc tính CONCH từ z (chỉ khi train)
            model.tut = nn.Linear(model.cls.in_features, TUT.shape[1]).to(dev)
        if a.pair_con:                                                     # T158: head chiếu cho contrastive cặp điểm (bỏ khi predict)
            model.pc = nn.Sequential(nn.Linear(model.cls.in_features, 512), nn.GELU(), nn.Linear(512, 128)).to(dev)
        pst = [0.0, 0.0, 0, 0]                                             # T158: tổng d cặp dương, tổng d cặp âm, số cặp dương, số cặp âm (giữa 2 lần đo)
        Qz = torch.zeros(0, 128, device=dev); Ql = torch.zeros(0, dtype=torch.long, device=dev)   # hàng đợi SupCon
        if a.obj_from:                                                     # nạp model đã train, đóng băng mọi thứ trừ head p_obj
            ck = torch.load(WORK / a.obj_from / f"fold{f}.pt", map_location="cpu", weights_only=False)
            assert ck["views"] == a.views and ck["hier"] == a.hier, "--views / --hier phải giống model nguồn"
            reset_lora(bb, ck["lora"]); model.load_state_dict({k: v for k, v in ck["heads"].items() if not k.startswith("obj.")}, strict=False)
            for n, p in model.named_parameters():
                p.requires_grad = n.startswith("obj.")
        cw = class_weights(tr.label[tr.label >= 0].to_numpy(), a.class_weight_pow).to(dev)
        stats = None
        if a.stain_p:                                                      # chỉ slide train của fold này -> slide giữ lại không rò vào augment
            if a.stain_mode == "randstainna":
                names = sorted(tr.image_filename.unique()); stats = slide_lab_stats(names, by_image=True).loc[names]
            else:
                stats = slide_lab_stats(tr.image_filename.unique()); stats = stats.loc[sorted(set(tr.image_filename.map(slide_of)))]
            print(f"--stain_p {a.stain_p} ({a.stain_mode}): {len(stats)} nguồn thống kê; L {stats.L.min():.0f}–{stats.L.max():.0f}, a {stats.A.min():.1f}–{stats.A.max():.1f}, b {stats.B.min():.1f}–{stats.B.max():.1f}", flush=True)
        tl = mk(CellSet(tr, views, True, a.jitter, a.gray_p, a.hue, a.ctx_drop, a.stain_p, stats, a.stain_mode, a.stain_keep_l, None if TUT is None else TUT[tr.index.to_numpy()]), batch_size=a.bs, drop_last=True,
                sampler=Sampler(tr.label.to_numpy(), w[tr.index], a.steps * a.accum * a.bs, SEED + f, a.neg_frac))
        vl = mk(CellSet(va, views, False, 0), batch_size=a.eval_bs)
        T_semi, ul_it = None, None
        if a.semi:                                                         # thầy–trò: tế bào không nhãn trên ảnh của CHÍNH fold train
            U = UPOOL[UPOOL.fold.isin(set(tr.fold.unique()))].reset_index(drop=True); wu = U.det_score.clip(lower=1e-3).to_numpy() ** a.u_det_pow
            ul = mk(UnlabSet(U, views, a.u_strong), batch_size=a.bs_u, drop_last=True,
                    sampler=torch.utils.data.WeightedRandomSampler(torch.as_tensor(wu / wu.sum()), a.steps * a.accum * a.bs_u, replacement=True, generator=torch.Generator().manual_seed(SEED + f)))
            ul_it = iter(ul); prior = torch.as_tensor(np.bincount(tr.label[tr.label >= 0], minlength=N_CLS) / max((tr.label >= 0).sum(), 1), dtype=torch.float32, device=dev)
            print(f"--semi fold {f}: {len(U)} tế bào không nhãn (> {a.far_px:g} px quanh GT) | u_w {a.u_w} ramp {a.u_ramp} | ema {a.ema} | tau {a.tau} (flex {a.flex}, min {a.tau_min}) | DA {a.da} | p_tb >= {a.pt_min}", flush=True)
        hl = mk(CellSet(hold, views, False, 0), batch_size=a.eval_bs)
        heads = [p for n, p in model.named_parameters() if not n.startswith("bb.") and p.requires_grad]
        groups = [g for g in (dict(params=[p for p in bb.parameters() if p.requires_grad], lr=a.lr_lora, weight_decay=1e-4),
                              dict(params=heads, lr=a.lr_head, weight_decay=1e-4)) if g["params"]]
        opt = torch.optim.AdamW(groups)
        warm = max(1, int(0.1 * a.steps))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, a.steps - warm))))
        best, best_state, step, run, t0 = -1.0, None, 0, 0.0, time.time()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if a.semi:
            T_semi = SemiTeacher(model, prior, a)
        scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda" and AMP_DT == torch.float16)   # fp16 (T4 / P100): co giãn loss tránh tràn gradient
        model.train(); opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(tl, 1):
            nb_ = 3 if TUT is not None else 2
            if a.pair_con:
                nv = len(views); xp_, pl = [t.to(dev, non_blocking=True) for t in batch[nv:2 * nv]], batch[2 * nv].to(dev); batch = batch[:nv] + batch[-2:]
            xs, y, q = [t.to(dev, non_blocking=True) for t in batch[:-nb_]], batch[-2].to(dev), batch[-1].to(dev)
            with torch.autocast(dev.type, dtype=AMP_DT, enabled=dev.type == "cuda" and AMP_DT != torch.float32):
                out, od, ob = model(xs)
            loss = loss_fn(out, od, ob, y, cw, a, q)
            if a.pair_con and (pl >= 0).any():                             # T158: contrastive (Hadsell 2006) trên embedding UNI2-h: z(q) GT vs z(p) 'kiểu DETR'
                v = pl >= 0
                with torch.autocast(dev.type, dtype=AMP_DT, enabled=dev.type == "cuda" and AMP_DT != torch.float32):
                    zq = model.last_z[v]; zp_ = model.norm(model.encode([x[v] for x in xp_]))
                ea, ep = F.normalize(model.pc(zq.float()).float(), dim=1), F.normalize(model.pc(zp_.float()).float(), dim=1)
                dd = (ea - ep).norm(dim=1); lab_p = pl[v].float()
                loss = loss + a.pair_con * (lab_p * dd ** 2 + (1 - lab_p) * F.relu(a.pair_margin - dd) ** 2).mean()
                with torch.no_grad():
                    pst[0] += float((dd * lab_p).sum()); pst[1] += float((dd * (1 - lab_p)).sum()); pst[2] += int(lab_p.sum()); pst[3] += int((1 - lab_p).sum())
            if TUT is not None:                                            # MSE thuộc tính CONCH, bỏ dòng không có mục tiêu
                T_ = batch[-3].to(dev); mk_ = ~torch.isnan(T_[:, 0])
                if mk_.any():
                    loss = loss + a.tutor_w * F.mse_loss(model.tut(model.last_z[mk_]).float(), T_[mk_])
            if a.group_w:
                loss = loss + a.group_w * group_loss(out, y, q, cw, Gm)
            if a.supcon:                                                   # B: SupCon trên z (gradient vào LoRA), nhãn 9 lớp (nền = 8)
                zp = F.normalize(model.proj(model.last_z.float()).float(), dim=1)
                lab = torch.where((y >= 0) & (q >= 0.5), y, torch.full_like(y, N_CLS))
                loss = loss + a.supcon * (supcon_soft_queue(zp, lab, Qz, Ql, a.supcon_t, Ms) if Ms is not None else supcon_queue(zp, lab, Qz, Ql, a.supcon_t, Wn))
                Qz = torch.cat([zp.detach(), Qz])[:a.supcon_queue]; Ql = torch.cat([lab, Ql])[:a.supcon_queue]
            if T_semi is not None:                                         # nhãn giả: CE trên p(c | tế bào) 8 lớp của bản MẠNH, KHÔNG đụng cột nền
                ub = [t.to(dev, non_blocking=True) for t in next(ul_it)]; nv = len(views)
                lab_u, keep_u = T_semi.pseudo(model, ub[:nv])
                if keep_u.any():
                    with torch.autocast(dev.type, dtype=AMP_DT, enabled=dev.type == "cuda" and AMP_DT != torch.float32):
                        ou = model([x[keep_u] for x in ub[nv:]])[0]
                    ramp = min(1.0, step / max(1, a.u_ramp))
                    loss = loss + a.u_w * ramp * F.cross_entropy(ou[:, :N_CLS].float(), lab_u[keep_u])
            loss = loss / a.accum
            scaler.scale(loss).backward(); run += loss.item()
            if i % a.accum:
                continue
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if T_semi is not None:
                T_semi.update()
            over = a.max_hours > 0 and (time.time() - t0) / 3600 > a.max_hours  # chốt thời gian (Kaggle cắt phiên ở 12 giờ) -> đo lần cuối rồi dừng
            if step % a.eval_every == 0 or step == a.steps or over:
                s = scores(*run_eval(model, vl, dev), va.gid.to_numpy())
                mem = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0
                print(f"fold {f} bước {step}/{a.steps} loss {run / a.eval_every:.3f} | fold giữ lại: macro-F1 {s['macro_f1']:.4f} acc {s['acc']:.4f}"
                      f" AUC p_obj {s['auc_obj']:.3f} | VRAM đỉnh {mem:.1f} GB ({time.time() - t0:.0f}s)")
                if T_semi is not None:
                    print(f"   [semi] {T_semi.report()}", flush=True)
                if a.pair_con:
                    print(f"   [contrastive] khoảng cách TB: cặp dương (cùng nhân) {pst[0] / max(pst[2], 1):.3f} ({pst[2]} cặp) | cặp âm (nhân khác / ngoài nhân) {pst[1] / max(pst[3], 1):.3f} ({pst[3]} cặp) | biên {a.pair_margin}", flush=True)
                    pst[:] = [0.0, 0.0, 0, 0]
                hist.append(dict(fold=f, step=step, **s)); run = 0.0
                crit = s["auc_obj"] if a.obj_from else s["macro_f1"] + a.sel_auc * np.nan_to_num(s["auc_obj"])
                if crit > best:
                    best, best_state = crit, (lora_state(bb), model.head_state(), step)
                model.train()
            if over:
                print(f"   [max_hours] {a.max_hours} giờ -> dừng ở bước {step}/{a.steps}, giữ checkpoint tốt nhất (bước {best_state[2]})", flush=True)
                break
        reset_lora(bb, best_state[0]); model.load_state_dict(best_state[1], strict=False)
        P, O, Y = run_eval(model, vl, dev); s = scores(P, O, Y, va.gid.to_numpy())
        h = scores(*run_eval(model, hl, dev), hold.gid.to_numpy()) if len(hold) else {}
        print(f"-> fold {f}: bước {best_state[2]} | fold giữ lại macro-F1 {s['macro_f1']:.4f} AUC p_obj {s['auc_obj']:.3f}"
              f" | val RIVA macro-F1 {h.get('macro_f1', float('nan')):.4f} acc {h.get('acc', float('nan')):.4f} AUC p_obj {h.get('auc_obj', float('nan')):.3f}")
        print("   F1 từng lớp (fold giữ lại):", {c: round(s[f"F1_{c}"], 3) for c in CLASSES})
        hist.append(dict(fold=f, step=f"chọn {best_state[2]}", **s, **{f"valRIVA_{k}": v for k, v in h.items()}))
        pos = (Y >= 0) & (va.gid.to_numpy() >= 0)
        oofs.append(pd.DataFrame(dict(gid=va.gid.to_numpy()[pos], fold=f, label=Y[pos], pred=P[pos].argmax(1), p_obj=O[pos]))
                    .join(pd.DataFrame(P[pos], columns=[f"p_{c}" for c in range(N_CLS)])))
        torch.save(dict(lora=best_state[0], heads=best_state[1], step=best_state[2], macro_f1=best, rank=a.rank, views=a.views, gray_p=a.gray_p, hue=a.hue, ctx_drop=a.ctx_drop, slide_pow=a.slide_pow, supcon=a.supcon, hard_beta=a.hard_beta, stain_p=a.stain_p, stain_mode=a.stain_mode, stain_keep_l=a.stain_keep_l, group_w=a.group_w, group_scheme=a.group_scheme,
                        hier=a.hier, obj=a.neg_ratio > 0 and not a.bg, obj_mlp=a.obj_mlp, bg=a.bg, nbr_eps=a.nbr_eps, trainval=a.trainval, backbone=a.backbone, nbr_mask=a.nbr_mask, nbr_dilate=a.nbr_dilate, shift_px=a.shift_px, pair_con=a.pair_con, pair_mask=a.pair_mask, pair_margin=a.pair_margin, pair_pos=a.pair_pos), out_dir / f"fold{f}.pt")
    # Bước 5: lưu lịch sử và kết quả trên các fold giữ lại.
    tag = f"{a.save}_folds{''.join(map(str, a.folds)) or 'all'}"
    pd.DataFrame(hist).to_csv(RES / f"{tag}_history.csv", index=False, float_format="%.4f")
    oof = pd.concat(oofs, ignore_index=True); oof.to_csv(RES / f"{tag}_oof.csv", index=False, float_format="%.4f")
    o = scores(oof[[f"p_{c}" for c in range(N_CLS)]].to_numpy(), oof.p_obj.to_numpy(), oof.label.to_numpy(), oof.gid.to_numpy())
    print(f"== {a.save}: OOF ({len(oof)} tế bào) macro-F1 {o['macro_f1']:.4f} acc {o['acc']:.4f} ->", RES / f"{tag}_oof.csv")


# ---------------- predict ----------------
# KHỐI DỰ ĐOÁN: chạy các mô hình fold trên danh sách nút, lấy trung bình, ghi CSV.
@torch.no_grad()
def predict(a, dev):
    fids = list(a.folds or range(N_FOLDS))
    cks = [torch.load(WORK / a.save / f"fold{f}.pt", map_location="cpu", weights_only=False) for f in fids]
    c0 = cks[0]; views = parse_views(c0["views"]); NBRM[0], NBRM[1] = float(c0.get("nbr_mask", 0.0)), int(c0.get("nbr_dilate", 2))
    if NBRM[0] > 0:
        print(f"M4: che nhân hàng xóm beta {NBRM[0]}, giãn {NBRM[1]} px (theo checkpoint)")
    nodes = pd.read_csv(WORK / a.nodes)
    nodes = nodes[nodes.split.isin(a.splits) & ((nodes.det_score >= a.min_det) | (nodes.source == "gt_added"))].reset_index(drop=True)
    if os.environ.get("RIVA_FOLD_MAP") and "fold" in nodes:                  # fold nút train theo đúng cách chia lúc train model (RIVA_FOLD_MAP), không theo nodes.csv
        fm = json.load(open(os.environ["RIVA_FOLD_MAP"])); nodes["fold"] = [fm.get(n, -1) if sp == "train" else -1 for n, sp in zip(nodes.image_filename, nodes.split)]
        print(f"RIVA_FOLD_MAP: fold nút train theo {os.environ['RIVA_FOLD_MAP']}", flush=True)
    if a.oof:                                                              # ảnh train: chỉ detection đã ghép GT, dự đoán bằng model fold CHƯA thấy ảnh đó
        if c0.get("trainval"):
            raise SystemExit("--oof không dùng được với model --trainval (fold của ảnh khác nodes.csv)")
        tr = nodes.split.eq("train")
        keep = (nodes.source != "gt_added") if a.oof_all else ((nodes.y_label >= 0) & (nodes.source != "gt_added"))
        nodes = nodes[~tr | keep].reset_index(drop=True)
        print(f"--oof: {int(nodes.split.eq('train').sum())} detection train {'(MỌI detection)' if a.oof_all else 'đã ghép GT'} (mỗi detection chỉ qua model fold của nó)")
    nfold = nodes.fold.to_numpy() if "fold" in nodes else np.full(len(nodes), -1)
    bb = lora_backbone(c0["backbone"], dev, c0["rank"], ckpt=False)
    bg = c0.get("bg", False)
    model = MSLoRA(bb, len(views), c0["hier"], c0["obj"], c0.get("obj_mlp", False), bg).to(dev).eval()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    P, O, cnt = np.zeros((len(nodes), N_CLS)), np.zeros(len(nodes)), np.zeros(len(nodes))
    groups = nodes.groupby("image_filename").indices
    ks = ([0, 2, 4, 6] if a.tta_n == 4 else range(8)) if a.tta else [0]
    for fid, ck in zip(fids, cks):
        reset_lora(bb, ck["lora"]); model.load_state_dict(ck["heads"], strict=False)
        for f, idx in tqdm(groups.items(), desc=f"fold model {fid} (bước {ck['step']})"):
            if a.oof:                                                      # ảnh train thuộc fold khác -> bỏ qua model này
                idx = idx[(nfold[idx] < 0) | (nfold[idx] == fid)]
                if not len(idx):
                    continue
            cnt[idx] += len(ks) * (2 if a.pred_gray else 1)
            img = raw_image(f); xy = nodes[["x", "y"]].to_numpy()[idx]; lab = mask_image(f) if NBRM[0] > 0 else None
            for i in range(0, len(idx), a.eval_bs):
                for k in ks:
                    for jit in ([None, (1.0, 1.0, 0.0)] if a.pred_gray else [None]):    # --pred_gray: trung bình bản màu + bản xám
                        xs = [x.to(dev) for x in make_views(img, xy[i:i + a.eval_bs], views, k, jit, tuple(a.ctx_fade) if a.ctx_fade else None, lab=lab)]
                        with torch.autocast(dev.type, dtype=AMP_DT, enabled=dev.type == "cuda" and AMP_DT != torch.float32):
                            out, _, ob = model(xs)
                        P[idx[i:i + a.eval_bs]] += leaf_logp(out, model.hier, bg).exp().cpu().numpy()
                        O[idx[i:i + a.eval_bs]] += torch.sigmoid(ob.float()).cpu().numpy() if ob is not None else 1.0
    P /= np.clip(cnt[:, None], 1, None); O /= np.clip(cnt, 1, None)
    if bg:                                                                 # P = xác suất chung -> plab = 1 - p_nền, logit = p(lớp | tế bào)
        O = P.sum(1); P = P / np.clip(O[:, None], 1e-8, None)
    d = nodes[["node_id", "image_filename", "split", "x", "y", "det_score"]].copy()
    d["source_gt"] = nodes.source.eq("gt_added").to_numpy(); d["y_label"] = nodes.y_label.to_numpy(); d["ord"] = 0.0; d["plab"] = O; d["fold"] = nfold
    d = d.join(pd.DataFrame(np.log(P + 1e-8), columns=[f"logit_{c}" for c in range(N_CLS)]))
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out = PRED_DIR / f"pred_{a.pred_name}.csv"; d.to_csv(out, index=False, float_format="%.5f")
    print(f"{d.image_filename.nunique()} ảnh, {len(d)} nút ({len(cks)} fold x {len(ks)} TTA) -> {out}")


if __name__ == "__main__":
    # Đọc tham số dòng lệnh.
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", required=True, help="thư mục checkpoint trong RIVA3_WORK (= tên thí nghiệm)")
    ap.add_argument("--views", nargs="+", default=["ctx:256:224", "nuc:64:112"], help="tên:px:đầu_vào (đầu_vào là bội của patch)")
    ap.add_argument("--hier", action="store_true", help="A4: head phân cấp Bethesda")
    ap.add_argument("--neg_ratio", type=float, default=0.0, help="A3: số mẫu âm = neg_ratio x số mẫu dương (0 = không có head p_obj)")
    ap.add_argument("--neg_frac", type=float, default=0.25, help="tỉ lệ mẫu âm trong mỗi batch")
    ap.add_argument("--far_px", type=float, default=33.0); ap.add_argument("--obj_w", type=float, default=1.0)
    ap.add_argument("--obj_from", default="", help="train riêng head p_obj trên model đã train (encoder + head lớp đóng băng)")
    ap.add_argument("--obj_mlp", action="store_true", help="head p_obj = MLP 2 lớp thay vì Linear")
    ap.add_argument("--bg", action="store_true", help="bước 2: lớp nền thứ 9 + nhãn mềm IoU (cần --neg_ratio > 0)")
    ap.add_argument("--pos_px", type=float, default=33.0, help="--bg: detection cách GT <= pos_px làm mẫu dương mềm")
    ap.add_argument("--soft_w", type=float, default=1.0, help="--bg: tổng trọng số mẫu mềm / tổng trọng số điểm GT trong mỗi lớp")
    ap.add_argument("--trainval", action="store_true", help="bản nộp cuối: ảnh val cũng được train (chia vào 5 fold theo slide)")
    ap.add_argument("--nbr_eps", type=float, default=0.0, help="--bg: nhãn mềm theo lớp lân cận Bethesda (NBR), ví dụ 0.2")
    ap.add_argument("--sel_auc", type=float, default=0.0, help="chọn bước theo macro-F1 + sel_auc x AUC p_obj (gợi ý 1 khi --bg)")
    ap.add_argument("--hard_oof", nargs="*", default=[], help="các file oof csv của lần chạy trước -> lặp cặp nhầm"); ap.add_argument("--hard_mult", type=float, default=3.0)
    ap.add_argument("--nodes", default="nodes.csv"); ap.add_argument("--backbone", default="uni2-h"); ap.add_argument("--device", default="cuda")
    ap.add_argument("--rank", type=int, default=2); ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--accum", type=int, default=4); ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_bs", type=int, default=64); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lr_lora", type=float, default=3e-4); ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--ord_w", type=float, default=0.5); ap.add_argument("--class_weight_pow", type=float, default=0.0)
    ap.add_argument("--jitter", type=float, default=0.1, help="biên độ jitter độ sáng / tương phản / bão hoà (0 = tắt)")
    ap.add_argument("--gray_p", type=float, default=0.0, help="xác suất chuyển MỌI góc nhìn sang ảnh xám khi train (chống lối tắt màu), ví dụ 0.5")
    ap.add_argument("--hue", type=float, default=0.0, help="biên độ xoay sắc độ (radian) khi train, ví dụ 0.3")
    ap.add_argument("--pred_gray", action="store_true", help="predict: trung bình dự đoán bản màu + bản xám")
    ap.add_argument("--ctx_fade", type=float, nargs=3, default=None, metavar=("R", "SOFT", "BETA"),
                    help="predict: che ngữ cảnh ngoài bán kính R px (crop gốc), viền mờ SOFT px, mức che BETA (1 = trắng hẳn), ví dụ 60 8 1")
    ap.add_argument("--stain_p", type=float, default=0.0, help="train: xác suất đổi crop sang kiểu nhuộm (LAB) của một slide train khác, giữ khác biệt màu trong slide (0 = tắt), ví dụ 0.8")
    ap.add_argument("--stain_mode", default="slide", choices=["slide", "randstainna"], help="slide: đổi theo thống kê cả slide nguồn -> slide đích thật; randstainna: chuẩn hoá theo thống kê chính crop, đích lấy mẫu từ phân bố Gauss (Shen et al. 2022)")
    ap.add_argument("--stain_keep_l", action="store_true", help="randstainna: giữ nguyên kênh sáng L, chỉ đổi màu a, b (không cháy sáng / mờ nhân)")
    ap.add_argument("--group_w", type=float, default=0.0, help="thiết kế 1: trọng số CE ở mức NHÓM lớp trên head phẳng (0 = tắt), ví dụ 0.3")
    ap.add_argument("--group_scheme", default="advisor", choices=list(GROUP_SCHEMES), help="advisor: NILM | INFL | ENDO | vảy bất thường; lesion: không tổn thương | tổn thương")
    ap.add_argument("--slide_pow", type=float, default=1.0, help="A: 1 = sampler như cũ; 0 = trong mỗi lớp, mọi SLIDE cùng tổng trọng số; 0.5 = ở giữa")
    ap.add_argument("--max_hours", type=float, default=0.0, help="dừng train sau N giờ (0 = không), giữ checkpoint tốt nhất — cho Kaggle (giới hạn 12 giờ / lần)")
    ap.add_argument("--semi", action="store_true", help="bán giám sát thầy (EMA) – trò trên tế bào KHÔNG nhãn của ảnh train (cần --bg)")
    ap.add_argument("--u_w", type=float, default=1.0); ap.add_argument("--u_ramp", type=int, default=500); ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--tau", type=float, default=0.9, help="ngưỡng tin cậy nhãn giả (trên p(c | tế bào) sau DA)"); ap.add_argument("--tau_min", type=float, default=0.5)
    ap.add_argument("--no_flex", dest="flex", action="store_false", help="tắt ngưỡng riêng từng lớp kiểu FlexMatch"); ap.add_argument("--no_da", dest="da", action="store_false", help="tắt căn phân bố")
    ap.add_argument("--pt_min", type=float, default=0.1, help="chỉ dùng tế bào thầy tin là TẾ BÀO (p_tb >= ngưỡng)"); ap.add_argument("--bs_u", type=int, default=8)
    ap.add_argument("--u_strong", type=float, default=0.4, help="biên độ jitter sáng / tương phản / bão hoà cho bản mạnh"); ap.add_argument("--u_det_pow", type=float, default=1.0, help="lấy mẫu tế bào không nhãn ∝ det_score^pow")
    ap.add_argument("--supcon", type=float, default=0.0, help="B: trọng số loss SupCon trên z (0 = tắt), ví dụ 0.1")
    ap.add_argument("--supcon_t", type=float, default=0.1); ap.add_argument("--supcon_queue", type=int, default=2048)
    ap.add_argument("--supcon_soft", action="store_true", help="SupCon MỀM: dương / âm theo độ giống nhãn mềm Bethesda (ASCUS giữa INFL-LSIL, ASCH gần HSIL); cần --supcon > 0")
    ap.add_argument("--hard_beta", type=float, default=2.0, help="B: trọng số cặp âm thuộc cặp lớp hay nhầm (1 = không ưu tiên)")
    ap.add_argument("--tutor", action="store_true", help="CONCH gia sư: nhiệm vụ phụ đoán 39 thuộc tính CONCH (t76/<--tutor_save>/t96_attr.npy) khi train; test không cần CONCH")
    ap.add_argument("--tutor_w", type=float, default=0.1); ap.add_argument("--tutor_save", default="ms_bg")
    ap.add_argument("--tta_n", type=int, default=8, help="predict --tta: số phép lật / xoay (8 = đủ, 4 = đồng nhất / xoay 180 / lật / lật + xoay 180)")
    ap.add_argument("--nbr_mask", type=float, default=0.0, help="M4: che mềm nhân HÀNG XÓM (mask CellposeSAM) mức BETA (0 = tắt, 1 = thay hẳn bằng màu nền) — cả train lẫn predict")
    ap.add_argument("--nbr_dilate", type=int, default=2, help="M4: giãn mask nhân hàng xóm (px)")
    ap.add_argument("--shift_px", type=float, default=0.0, help="v5': train: dịch tâm crop điểm GT ngẫu nhiên trong đĩa bán kính R px (0 = tắt), ví dụ 8 (~p75 lệch tâm detector)")
    ap.add_argument("--shift_rare", type=float, default=1.0, help="v5': nhân bán kính dịch cho lớp hiếm ENDO / ASCUS / ASCH / SCC, ví dụ 1.5")
    ap.add_argument("--pair_con", type=float, default=0.0, help="T158 (ý thầy, cách B): trọng số contrastive cặp (điểm GT, điểm 'kiểu DETR') trên embedding UNI2-h; dương = trong nhân đúng, âm = nhân khác / ngoài nhân (0 = tắt), ví dụ 0.1")
    ap.add_argument("--pair_margin", type=float, default=1.0, help="T158: biên khoảng cách cho cặp âm (embedding chuẩn hoá, d ∈ [0, 2])")
    ap.add_argument("--pair_pos", type=float, default=0.5, help="T158: xác suất lấy cặp dương"); ap.add_argument("--pair_nb", type=float, default=0.7, help="T158: cặp âm lấy ở nhân hàng xóm với xác suất này, còn lại ngoài nhân")
    ap.add_argument("--pair_mask", default="nuclick", choices=["nuclick", "cellpose"], help="T158: vùng nhân đúng = mask NuClick tại điểm GT (cần t158_nuclick_masks.py) hay instance CellposeSAM")
    ap.add_argument("--ctx_drop", type=float, default=0.0, help="train: xác suất che ngữ cảnh ngẫu nhiên (R 50-90 px, BETA 0.5-1)")
    ap.add_argument("--folds", type=int, nargs="*", default=[]); ap.add_argument("--limit_images", type=int, default=0)
    ap.add_argument("--limit_eval", type=int, default=0); ap.add_argument("--no_ckpt", action="store_true")
    ap.add_argument("--predict", action="store_true"); ap.add_argument("--pred_name", default="")
    ap.add_argument("--splits", nargs="+", default=["val", "test"]); ap.add_argument("--min_det", type=float, default=0.01)
    ap.add_argument("--tta", action="store_true", help="predict: trung bình 8 lật / xoay")
    ap.add_argument("--oof_all", action="store_true", help="cùng --oof: giữ MỌI detection của ảnh train (cho GNN t74), không chỉ detection đã ghép GT")
    ap.add_argument("--oof", action="store_true", help="predict: ảnh train chỉ lấy detection đã ghép GT, dự đoán bằng model fold chưa thấy ảnh (cho t68 hiệu chỉnh)")
    a = ap.parse_args()
    assert not a.bg or (a.neg_ratio > 0 and not a.hier and not a.obj_from), "--bg cần --neg_ratio > 0, không dùng cùng --hier / --obj_from"
    assert a.nbr_eps == 0 or a.bg, "--nbr_eps cần --bg"
    a.S_nbr = torch.as_tensor(smooth_matrix(a.nbr_eps))
    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    if a.predict:
        assert a.pred_name, "--predict cần --pred_name"
        predict(a, dev)
    else:
        train(a, dev)
