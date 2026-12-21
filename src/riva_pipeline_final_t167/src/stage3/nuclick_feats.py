"""Đặc trưng NHÂN bằng NuClick (MONAI pathology_nuclick_annotation, point prompt) tại từng nút detector — cho T134 (--nuclick).
Ý thầy: "điểm DETR nằm trong vùng nhân -> positive, ngoài -> negative; Confidence = mức khớp với vùng nhân thật; Confidence cao -> dùng hình thái".
Ở đây không có nhân "thật" lúc test -> đo bằng các đại lượng KHÔNG cần nhãn, để LightGBM của T134 tự học ngưỡng / cổng:
  nc_area      diện tích mask NuClick (px ảnh gốc)          nc_cdist  khoảng cách click -> tâm mask (click lệch tâm nhân / ngoài nhân)
  nc_stab      Dice TB giữa mask(click tại nút) và mask(click lệch ±J px, 4 hướng) — click giữa nhân thật -> mask ổn định
  nc_pc, nc_pm xác suất NuClick tại click / TB trong mask   nc_ecc, nc_sol, nc_circ  hình thái mask (lệch tâm, độ đặc, độ tròn)
  nc_od, nc_gstd  mật độ quang TB / độ lệch chuẩn xám TRONG mask (chỉ nhân, không tế bào chất)
  nc_cp        Dice với nhân CellposeSAM chứa nút (tự bỏ nếu thiếu mask ở split nào đó)
Kết quả thăm dò T153 (20 ảnh val): scale 0.5 tốt nhất (Dice với CellposeSAM trung vị .81); Dice giảm dần khi dịch click (d8 .77, d16 .47).
"""
# THƯ VIỆN (số đo nhân từ NuClick)
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, cKDTree

PS = 128


# Nạp mạng NuClick của MONAI.
def load_nuclick(bundle, dev):
    from monai.networks.nets import BasicUNet
    pts = sorted(Path(bundle).expanduser().rglob("model.pt"))
    assert pts, f"không thấy model.pt trong {bundle}"
    sd = torch.load(pts[0], map_location="cpu")
    sd = sd["model"] if isinstance(sd, dict) and isinstance(sd.get("model"), dict) else sd
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    net = BasicUNet(spatial_dims=2, in_channels=5, out_channels=1, features=(32, 64, 128, 256, 512, 32))
    net.load_state_dict(sd); return net.to(dev).eval()


# Cắt cửa sổ ảnh quanh một điểm.
def window(img_t, c, s):
    """Patch RGB (3, 128, 128) trong -1..1, tâm c (toạ độ ảnh), thu phóng s; trả cả gốc cửa sổ."""
    H, W = img_t.shape[-2:]; src = PS / s; x0, y0 = c[0] - src / 2, c[1] - src / 2
    g = (np.arange(PS) + 0.5) / s
    gx, gy = np.meshgrid(x0 + g - 0.5, y0 + g - 0.5)
    grid = torch.from_numpy(np.stack([gx / (W - 1) * 2 - 1, gy / (H - 1) * 2 - 1], -1)[None]).float()
    p = F.grid_sample(img_t, grid, mode="bilinear", padding_mode="border", align_corners=True)[0]
    return p / 127.5 - 1, (x0, y0)


# Đổi điểm nhắc thành ảnh đầu vào cho NuClick.
def dot(xy, x0, y0, s):
    m = torch.zeros(1, PS, PS)
    for q in xy:
        u, v = int((q[0] - x0) * s), int((q[1] - y0) * s)
        if 0 <= u < PS and 0 <= v < PS:
            m[0, v, u] = 1.0
    return m


# Chỉ giữ khối mask chứa điểm nhắc.
def keep_cc(m, u, v):
    lab, n = ndi.label(m)
    if n == 0:
        return m
    c = lab[v, u] if 0 <= u < PS and 0 <= v < PS else 0
    if c == 0:
        c = 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1))))
    return lab == c


# Đo hình dạng và độ đậm của nhân.
def shape_feats(m):
    yy, xx = np.nonzero(m)
    if len(yy) < 5:
        return np.nan, np.nan, np.nan
    cv = np.cov(np.stack([xx, yy]).astype(float)); ev = np.sort(np.linalg.eigvalsh(cv))
    ecc = float(np.sqrt(max(0.0, 1 - ev[0] / max(ev[1], 1e-9))))
    try:
        sol = len(yy) / max(ConvexHull(np.stack([xx, yy], 1)).volume, 1.0)
    except Exception:
        sol = np.nan
    per = (m ^ ndi.binary_erosion(m)).sum(); circ = 4 * np.pi * len(yy) / max(per, 1) ** 2
    return ecc, float(min(sol, 1.0)), float(circ)


# Tính số đo cho mọi nút trong một ảnh.
def image_feats(net, dev, img, xy, others, s, J, cp=None, bs=256, ref=None):
    """img uint8 (H, W, 3); xy (N, 2) nút; others: (M, 2) điểm 'nhân khác'. Trả mảng (N, 11).
    ref (N, 2) điểm GT ghép với nút (NaN = không có): thêm cột 12 = Dice(mask click tại nút, mask click tại GT) = "Confidence" của thầy."""
    nk = 5 + (ref is not None)
    img_t = torch.from_numpy(np.array(img, copy=True)).permute(2, 0, 1)[None].float()
    tree = cKDTree(others) if len(others) else None
    dirs = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], float) * J
    X, meta = [], []
    for i, c in enumerate(xy):
        p, (x0, y0) = window(img_t, c, s)
        oth = others[[k for k in tree.query_ball_point(c, PS / s) if np.hypot(*(others[k] - c)) > 10]] if tree is not None else np.zeros((0, 2))
        neg = dot(oth, x0, y0, s)
        cl = [c + d for d in [np.zeros(2)] + list(dirs)]                   # cùng cửa sổ, chỉ dời click -> mask cùng toạ độ
        if ref is not None:
            cl.append(ref[i] if np.isfinite(ref[i]).all() else c)
        for q in cl:
            X.append(torch.cat([p, dot([q], x0, y0, s), neg], 0)); meta.append((i, x0, y0))
    prob = []
    with torch.no_grad():
        for k in range(0, len(X), bs):
            prob.append(torch.sigmoid(net(torch.stack(X[k:k + bs]).to(dev)))[:, 0].cpu().numpy())
    prob = np.concatenate(prob) if prob else np.zeros((0, PS, PS))
    gray = img.astype(np.float32).mean(2); od = -np.log(np.clip(img.astype(np.float32) / 255.0, 1 / 255, 1)).mean(2)
    out = np.full((len(xy), 11 + (ref is not None)), np.nan, np.float32); u0 = v0 = PS // 2
    for i, c in enumerate(xy):
        P = prob[nk * i:nk * i + nk]; x0, y0 = meta[nk * i][1:]
        if ref is not None and np.isfinite(ref[i]).all():
            ur, vr = int((ref[i][0] - x0) * s), int((ref[i][1] - y0) * s); m0, mr = keep_cc(P[0] > 0.5, u0, v0), keep_cc(P[5] > 0.5, ur, vr)
            if not (0 <= ur < PS and 0 <= vr < PS):
                mr = np.zeros_like(m0)
            out[i, 11] = 2 * (m0 & mr).sum() / (m0.sum() + mr.sum()) if (m0.sum() + mr.sum()) else 0.0
        M = [keep_cc(P[0] > 0.5, u0, v0)]
        for j, d in enumerate(dirs):
            M.append(keep_cc(P[j + 1] > 0.5, int(u0 + d[0] * s), int(v0 + d[1] * s)))
        m = M[0]; a = m.sum()
        if a == 0:
            out[i, :2] = 0.0; out[i, 3] = float(P[0][v0, u0]); continue
        dc = [2 * (m & mm).sum() / (a + mm.sum()) if (a + mm.sum()) else 0.0 for mm in M[1:]]
        yy, xx = np.nonzero(m); fy = np.clip((y0 + (yy + 0.5) / s).astype(int), 0, img.shape[0] - 1); fx = np.clip((x0 + (xx + 0.5) / s).astype(int), 0, img.shape[1] - 1)
        cd = np.hypot(xx.mean() - u0, yy.mean() - v0) / s
        ecc, sol, circ = shape_feats(m)
        cpd = np.nan
        if cp is not None:
            lid = cp[min(max(int(c[1]), 0), cp.shape[0] - 1), min(max(int(c[0]), 0), cp.shape[1] - 1)]
            if lid:
                inst = cp == lid; inter = inst[fy, fx].sum() / s ** 2; cpd = 2 * inter / (a / s ** 2 + inst.sum())   # pixel patch = 1/s² pixel gốc
            else:
                cpd = 0.0
        out[i, :11] = [a / s ** 2, cd, float(np.mean(dc)), float(P[0][v0, u0]), float(P[0][m].mean()), ecc, sol, circ,
                  float(od[fy, fx].mean()), float(gray[fy, fx].std()), cpd]
    return out


COLS = ["nc_area", "nc_cdist", "nc_stab", "nc_pc", "nc_pm", "nc_ecc", "nc_sol", "nc_circ", "nc_od", "nc_gstd", "nc_cp"]


# Tính cho cả bảng nút.
def nuclick_features(df, img_file, bundle, scales=(0.5,), J=6.0, oth_min=0.05, dev="cuda", load_mask=None, cache=None):
    """df: x, y (toạ độ ảnh), image_filename, split, det_score. Trả DataFrame cùng thứ tự df, cột nc_* (hậu tố _s<scale> nếu nhiều scale)."""
    if cache is not None and Path(cache).exists():
        F_ = pd.read_csv(cache)
        if len(F_) == len(df):
            print(f"   NuClick: dùng cache {cache}", flush=True); return F_
    dev = torch.device(dev if torch.cuda.is_available() else "cpu"); net = load_nuclick(bundle, dev); t0 = time.time()
    cols = [c + (f"_s{s:g}" if len(scales) > 1 else "") for s in scales for c in COLS]
    out = np.full((len(df), len(cols)), np.nan, np.float32); groups = list(df.groupby(["image_filename", "split"]).indices.items())
    for k, ((n, sp), idx) in enumerate(groups):
        with Image.open(img_file(n, sp)) as im:
            img = np.asarray(im.convert("RGB"))
        cp = None
        if load_mask is not None:
            try:
                cp = load_mask(n); cp = None if cp is None else np.asarray(cp)
            except Exception:
                cp = None
        g = df.iloc[idx]; xy = g[["x", "y"]].to_numpy(float); oth = xy[g.det_score.to_numpy() >= oth_min]
        out[idx] = np.concatenate([image_feats(net, dev, img, xy, oth, s, J, cp) for s in scales], 1)
        if k % 25 == 0:
            print(f"   NuClick {k + 1}/{len(groups)} ảnh ({(time.time() - t0) / 60:.1f} phút)", flush=True)
    F_ = pd.DataFrame(out, columns=cols)
    for c in [c for c in cols if c.startswith("nc_cp")]:                  # thiếu mask CellposeSAM ở một split -> bỏ (tránh lệch phân bố)
        cov = F_[c].notna().groupby(df.split.to_numpy()).mean()
        print(f"   {c}: tỉ lệ có mask CellposeSAM theo split {cov.round(3).to_dict()}", flush=True)
        if (cov < 0.9).any():
            F_ = F_.drop(columns=c); print(f"   -> bỏ {c}", flush=True)
    if cache is not None:
        F_.to_csv(cache, index=False, float_format="%.5f")
    return F_
