"""T156 — PIPELINE THEO Ý THẦY (thay khối v6 LightGBM + T134 bằng MỘT mạng học end-to-end trên nút detector).

  ảnh ─► [DETR cố định: Co-DETR top1 jht010312] ─► điểm (nút)
             │                                 │
             │            ┌────────────────────┼─────────────────────────┐
             ▼            ▼                    ▼                         ▼
     crop 224 quanh điểm  NuClick(point prompt) ─► mask nhân      Tier66 tại điểm (Kong)
     UNI2-h + LoRA (v5 / v5′: train với crop dịch ngẫu nhiên)    + hình thái mask (diện tích, tròn, OD…)
             │            │                                              │
             │            ▼                                              ▼
             │      Confidence head ĉ  ── học khớp c = Dice(mask tại điểm, mask tại GT)
             │            │                                              │
             │            └──► cổng g = σ((ĉ − θ)/0.05)  (θ học được) ──► g · Linear(Tier66 ‖ hình thái)
             ▼                                                           │
        Linear(z) ───────────── HỢP NHẤT: concat  |  cross-attention ◄───┘
                                         │
                                         ▼
                 khối phân lớp 9 lớp (8 Bethesda + nền): Δ logit cộng vào logit v5 (khởi tạo 0)
                                         │
                                         ▼
                 KHỐI ĐIỀU CHỈNH PHÂN BỐ XÁC SUẤT: logit / T + β·log prior + b   (T, β, b học được)
                                         │
                                         ▼
                  conf = det^α · (p_c / p_max) · p_tb^γ  -> file nộp (t51 / t149)
  Loss: CE 9 lớp (trọng số lớp) + λ_c · BCE(ĉ, c) + λ_s · SupCon trên vector hợp nhất (dương = cùng lớp, nền = âm; "Contrastive Loss" của thầy)
  Train theo giai đoạn (như thầy): [1] DETR cố định -> [2] fine-tune UNI2-h (v5′, run_v5s.sh) -> [3] UNI2-h cố định, train khối hợp nhất + Confidence
                                   -> [4] mọi thứ cố định, chỉ train khối điều chỉnh xác suất.
  T156e (--img_ctx, 2026-12-08): THÊM NGỮ CẢNH ẢNH (lý do v6 LightGBM thắng): Tier66/NuClick của nút so với các nút CÙNG ẢNH (x − trung vị ảnh, hạng % trong ảnh;
    trọng số p_tb) đi QUA cổng cùng Tier66 gốc; R/A của v6 (z, log p trừ trung bình ảnh; diện tích nhân / trung vị ảnh, mật độ nhân) vào nhánh r KHÔNG qua cổng.
  T156f (--cls_only): chẩn đoán T156e cho thấy plab của head (thứ hạng tế bào/nền) KHÔNG chuyển RT-DETR -> Co-DETR -> head chỉ học p(c | tb), plab giữ v5 (như v6).
  T156h (2026-12-08, sau T156g: nhánh z TUYỆT ĐỐI làm head học thuộc, acc nút có nhãn −3…−5 điểm; nút nền KHÔNG phải nguyên nhân):
    --m_rel  M qua cổng CHỈ giữ phần so trong ảnh (154), bỏ Tier66/NuClick tuyệt đối (77)
    --v5_in  đưa ý kiến v5 (log p 9 lớp + log p(c | tb) 8) vào khối hợp nhất — v6 LightGBM có đặc trưng này, head thầy thì chưa
    --kl λ   phạt λ·KL(p_v5(c|tb) ‖ p_head(c|tb)) trên MỌI nút của batch -> Δ chỉ đổi khi có bằng chứng
    --conf_pre N  học Confidence head RIÊNG N epoch (chỉ BCE) rồi ĐÓNG BĂNG trong giai đoạn 3 -> cổng có nghĩa ngay từ epoch 1 (Confidence không bị chọn epoch chung với Δ)
    Mốc: v6 LightGBM flat_allR trên CÙNG thước đo CV (fold_map, chỉ đổi lớp) = +.0128 (4/5 fold).
  KHÔNG làm: train chung DETR + CellposeSAM (không khả vi qua point prompt, không đủ GPU); RL cho LightGBM (không còn LightGBM).

Dữ liệu: dùng lại thư mục t76 (keepers.csv, z_train.npy = z OOF ảnh train, z_eval_f*.npy) — nút train = detection RT-DETR (OOF như v5/v6), val/test = nút top1.
Chạy:
  python -u src/stage2/t156_advisor.py prep    --save ms_bgT1 --bundle ~/riva/monai_bundles          # Tier66 + NuClick + nhãn Confidence cho mọi nút
  python -u src/stage2/t156_advisor.py train   --save ms_bgT1 --oof MS_bg_oofall --tag adv_cat --fuse concat
  python -u src/stage2/t156_advisor.py predict --save ms_bgT1 --base MS_bgT1 --base_fold "MS_bgT1_f{f}" --tag adv_cat --name ADV_cat
"""
# THƯ VIỆN
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import cKDTree

from config import WORK, N_FOLDS, SEED, CLASSES, ANN_DIR, to_geom, load_mask
from t76_gnn_context import root, joint_logp, conf_of, aligned, softmax, ring_hist, RES, fit_pca, apply_pca
from t74_gnn_dedup import fold_map

N_CLS = len(CLASSES); BG = N_CLS


# ---------------- [prep] Tier66 + NuClick + nhãn Confidence ----------------
# Tìm nhãn thật gần mỗi nút, dùng tạo đích cho Confidence.
def gt_ref(K, r):
    """Điểm GT gần nhất ≤ r px cho từng nút (toạ độ hình học), NaN nếu không có / split không có nhãn."""
    ref = np.full((len(K), 2), np.nan)
    for sp in ("train", "val"):
        ann = pd.read_csv(ANN_DIR / f"{sp}.csv"); G = {n: to_geom(g[["x", "y"]].to_numpy(float)) for n, g in ann.groupby("image_filename")}
        for n, idx in K.groupby("image_filename").indices.items():
            if K.split.iat[idx[0]] != sp or n not in G:
                continue
            d, j = cKDTree(G[n]).query(K[["x", "y"]].to_numpy(float)[idx]); ok = d <= r
            ref[idx[ok]] = G[n][j[ok]]
    return ref


# CHUẨN BỊ: tính trước Tier66, NuClick và nhãn Confidence cho mọi nút.
def prep(a):
    from t134_objectness import img_file
    from tier66_kong import scalar_features
    from nuclick_feats import load_nuclick, image_feats
    D = root(a); K = pd.read_csv(D / "keepers.csv"); XY = K[["x", "y"]].to_numpy(float)
    groups = list(K.groupby(["image_filename", "split"]).indices.items()); t0 = time.time()
    if not (D / "t66.npy").exists():
        T = np.zeros((len(K), 66), np.float32)

        def one(item):
            (n, sp), idx = item
            with Image.open(img_file(n, sp)) as im:
                return idx, scalar_features(np.asarray(im.convert("RGB")), XY[idx])[66]
        with ThreadPoolExecutor(a.workers) as ex:
            for k, (idx, v) in enumerate(ex.map(one, groups)):
                T[idx] = np.nan_to_num(v, nan=0, posinf=0, neginf=0)
                if k % 100 == 0:
                    print(f"   Tier66 {k + 1}/{len(groups)} ảnh ({(time.time() - t0) / 60:.1f} phút)", flush=True)
        np.save(D / "t66.npy", T); print(f"-> t66.npy {T.shape}", flush=True)
    if not (D / "nc.npy").exists():
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); net = load_nuclick(a.bundle, dev)
        ref = gt_ref(K, a.ref_px); NC = np.full((len(K), 12), np.nan, np.float32); t0 = time.time()
        for k, ((n, sp), idx) in enumerate(groups):
            with Image.open(img_file(n, sp)) as im:
                img = np.asarray(im.convert("RGB"))
            try:
                cp = load_mask(n); cp = None if cp is None else np.asarray(cp)
            except Exception:
                cp = None
            NC[idx] = image_feats(net, dev, img, XY[idx], XY[idx], a.scale, 6.0, cp, ref=ref[idx])
            if k % 100 == 0:
                print(f"   NuClick {k + 1}/{len(groups)} ảnh ({(time.time() - t0) / 60:.1f} phút)", flush=True)
        np.save(D / "nc.npy", NC[:, :11]); np.save(D / "nc_tgt.npy", NC[:, 11]); print(f"-> nc.npy {NC[:, :11].shape}, nc_tgt.npy", flush=True)
    NC, tg = np.load(D / "nc.npy"), np.load(D / "nc_tgt.npy")
    for sp in ("train", "val"):
        m = (K.split == sp).to_numpy(); y = K.Y.to_numpy()[m]; t = np.nan_to_num(tg[m], nan=0.0)
        print(f"{sp}: Confidence (Dice với nhân tại GT) TB: nút có nhãn {t[y != BG].mean():.3f} | nút nền {t[y == BG].mean():.3f} | nút có GT ≤ {a.ref_px:g} px {np.isfinite(tg[m]).mean():.1%}", flush=True)
    print("=== DONE prep", flush=True)


# ---------------- mô hình ----------------
# KHỐI HIỆU CHỈNH (AdvisorHead): nhận ý kiến v5 cùng các số đo, xuất phần cộng thêm Δ.
class AdvisorHead(nn.Module):
    # Khai báo các lớp mạng. Lớp ra khởi tạo bằng 0 nên lúc đầu kết quả đúng bằng v5.
    def __init__(self, dz, dm, dc, dr, d=256, fuse="concat", drop=0.2, ntok=8, clip=0.0):
        super().__init__()
        self.fuse, self.ntok, self.clip = fuse, ntok, clip
        self.z = nn.Sequential(nn.LayerNorm(dz), nn.Linear(dz, d), nn.GELU(), nn.Dropout(drop))
        self.conf = nn.Sequential(nn.Linear(11 + dc, 64), nn.GELU(), nn.Linear(64, 1))          # Confidence head: đặc trưng NuClick + det, p_tb
        self.theta = nn.Parameter(torch.tensor(0.5))                                              # ngưỡng Confidence (học được)
        self.m = nn.Linear(dm, d)                                                                 # "đưa Tier66 qua một phép biến đổi tuyến tính"
        self.r = nn.Sequential(nn.Linear(dr, d), nn.GELU()) if dr else None                       # (tuỳ chọn) ngữ cảnh ảnh
        if fuse == "xattn":                                                                       # vector Tier66 hỏi các token của z
            self.tok = nn.Linear(dz // ntok, d); self.att = nn.MultiheadAttention(d, 4, dropout=drop, batch_first=True); self.ln = nn.LayerNorm(d)
        nin = d * (2 + (dr > 0)) + dc
        self.mix = nn.Sequential(nn.LayerNorm(nin), nn.Linear(nin, d), nn.GELU(), nn.Dropout(drop))
        self.out = nn.Linear(d, N_CLS + 1); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.proj = nn.Linear(d, 128)                                                             # cho SupCon
        self.T_log = nn.Parameter(torch.zeros(1)); self.beta = nn.Parameter(torch.zeros(1)); self.b = nn.Parameter(torch.zeros(N_CLS + 1))   # khối điều chỉnh phân bố

    # Tính: Confidence -> cổng g -> nhánh đo đạc (qua cổng) + nhánh ngữ cảnh -> trộn -> Δ -> cộng vào v5.
    def forward(self, z, m, nc, c, r, base, logprior):
        chat = self.conf(torch.cat([nc, c], 1)).squeeze(1)
        g = torch.sigmoid((torch.sigmoid(chat) - self.theta) / 0.05)
        hm = g[:, None] * self.m(m); hz = self.z(z)
        if self.fuse == "xattn":
            B = z.shape[0]; tk = self.tok(z.view(B, self.ntok, -1))
            hz = hz + self.ln(self.att(hm[:, None], tk, tk, need_weights=False)[0][:, 0])
        parts = [hz, hm, c] + ([self.r(r)] if self.r is not None else [])
        h = self.mix(torch.cat(parts, 1))
        dl = self.out(h)
        if self.clip:                                                                             # residual BỊ CHẶN (như HieraNuc): |Δ| ≤ clip
            dl = self.clip * torch.tanh(dl / self.clip)
        logits = base + dl; self._dl = dl                                                   # _dl: cho phạt KL (T156h)
        adj = logits / torch.exp(self.T_log) + self.beta * logprior + self.b
        return adj, chat, g, F.normalize(self.proj(h), dim=1)


# SupCon: tế bào cùng lớp có đặc trưng gần nhau.
def supcon(e, y, t=0.1):
    """SupCon: neo = nút có nhãn; dương = cùng lớp; nút nền chỉ làm âm."""
    s = e @ e.t() / t; n = len(y); eye = torch.eye(n, dtype=torch.bool, device=e.device)
    s = s.masked_fill(eye, -1e4); pos = (y[:, None] == y[None]) & ~eye & (y[:, None] != BG)
    lp = s - torch.logsumexp(s, 1, keepdim=True); k = pos.sum(1)
    ok = k > 0
    return -(lp * pos).sum(1)[ok].div(k[ok]).mean() if ok.any() else s.new_zeros(())


# So một nhân với các nhân khác trong cùng ảnh.
def rel_in_image(K, X, w):
    """So trong ảnh (như t157): d = x − trung vị có trọng số w (p_tb) của các nút cùng ảnh; q = hạng phần trăm có trọng số. NaN giữ NaN."""
    d = np.full_like(X, np.nan); q = np.full_like(X, np.nan)
    for _, idx in K.groupby("image_filename", sort=False).indices.items():
        ww = w[idx]
        for j in range(X.shape[1]):
            x = X[idx, j]; ok = np.isfinite(x)
            if ok.sum() < 2:
                continue
            xs, ws = x[ok], ww[ok]; o = np.argsort(xs, kind="stable"); cw = np.cumsum(ws[o]); tot = cw[-1]
            med = xs[o][min(np.searchsorted(cw, 0.5 * tot), len(xs) - 1)]; d[idx[ok], j] = xs - med
            r = np.empty(len(xs)); r[o] = (cw - 0.5 * ws[o]) / tot; q[idx[ok], j] = r
    return d.astype(np.float32), q.astype(np.float32)


# Chuẩn hoá ít bị ảnh hưởng bởi giá trị ngoại lai (trung vị, IQR).
def rstd(X, st=None):
    """Chuẩn hoá bền theo thống kê train (trung vị / IQR), NaN -> 0, chặn ±5."""
    if st is None:
        med = np.nanmedian(X, 0); iqr = np.nanpercentile(X, 75, 0) - np.nanpercentile(X, 25, 0); st = (med, np.where(iqr > 1e-6, iqr, 1.0))
    return np.clip(np.nan_to_num((X - st[0]) / st[1], nan=0.0, posinf=0.0, neginf=0.0), -5, 5).astype(np.float32), st


# Confidence tính trước (thí nghiệm).
def nuc_conf(NC, tg, S, fit):
    """T165: Confidence 'nhân thật' TÍNH TRƯỚC (không phụ thuộc detector): hồi quy logistic trên 11 số NuClick -> P(Dice với nhân GT > .5).
    Học trên nút train (nc_tgt), lưu hệ số trong S['c']; dùng để lọc NHÓM THAM CHIẾU của A NuClick."""
    X = np.asarray(NC, np.float64)
    if fit:
        from sklearn.linear_model import LogisticRegression
        mu = np.nanmean(X, 0); sd = np.nanstd(X, 0); sd = np.where(sd > 1e-9, sd, 1.0)
        Xs = np.nan_to_num((X - mu) / sd); y = (np.nan_to_num(tg, nan=0.0) > 0.5).astype(int)
        lr = LogisticRegression(max_iter=1000).fit(Xs, y); S["c"] = (np.r_[lr.coef_[0], lr.intercept_[0]], np.r_[mu, sd])
        from sklearn.metrics import roc_auc_score
        print(f"   [T165] Confidence trước (LR trên NuClick 11): AUC train {roc_auc_score(y, lr.decision_function(Xs)):.3f} | tỉ lệ nút nhân thật {y.mean():.1%}", flush=True)
    wb, ms = S["c"]; k = X.shape[1]
    return (1 / (1 + np.exp(-(np.nan_to_num((X - ms[:k]) / ms[k:]) @ wb[:k] + wb[k])))).astype(np.float32)


# Số đo ngữ cảnh lấy từ mask NuClick (thí nghiệm).
def a_nuclick(K, NC, w):
    """T165: A (như ctx_feats của v6) nhưng tính từ nhân NuClick tại CÁC NÚT thay vì mọi nhân CellposeSAM:
    log diện tích nhân − trung vị có trọng số w của ảnh, trung vị đó, tổng trọng số nút tham chiếu trong 50 / 100 px (trừ chính nó), số nút trong 100 px."""
    a = np.asarray(NC[:, 0], np.float64); la = np.where(a > 0, np.log(np.maximum(a, 1e-6)), np.nan)
    out = np.full((len(K), 5), np.nan, np.float32); XY = K[["x", "y"]].to_numpy(float)
    for _, idx in K.groupby("image_filename", sort=False).indices.items():
        xy = XY[idx]; tr = cKDTree(xy); out[idx, 4] = [len(v) - 1 for v in tr.query_ball_point(xy, 100)]
        x, ww = la[idx], np.where(np.isfinite(la[idx]), w[idx], 0.0)
        if ww.sum() <= 1e-6:
            continue
        ok = ww > 0; o = np.argsort(x[ok], kind="stable"); cw = np.cumsum(ww[ok][o]); med = x[ok][o][min(np.searchsorted(cw, 0.5 * cw[-1]), ok.sum() - 1)]
        out[idx, 0] = x - med; out[idx, 1] = med
        for col, r in ((2, 50), (3, 100)):
            out[idx, col] = [ww[v].sum() - ww[i] for i, v in enumerate(tr.query_ball_point(xy, r))]
    return out


# GHÉP ĐẶC TRƯNG: M = số đo hình thái (qua cổng), R = ngữ cảnh ảnh.
def feats(D, K, sl, base, stats=None, rings=False, img_ctx=False, Zp=None, m_rel=False, a_src="cellpose"):
    """Đặc trưng cho head. stats = None -> học thống kê chuẩn hoá (train); dict -> dùng lại (predict).
      M  (qua CỔNG Confidence) : Tier66 ‖ NuClick (77)  [+ --img_ctx: (x − trung vị ẢNH) 77 ‖ hạng phần trăm trong ẢNH − 0.5  77]
      R  (KHÔNG qua cổng)      : [--img_ctx: R của v6 = z PCA và log p v5 trừ trung bình ảnh (64 + 9) ‖ A của v6 (5)]  [+ --rings: vành 36]
    Trọng số 'trong ảnh' = p_tế_bào của v5 (nút nền ít ảnh hưởng), như v6."""
    fit = stats is None; S = {} if fit else stats
    T66 = np.load(D / "t66.npy", mmap_mode="r")[sl]; NC = np.load(D / "nc.npy", mmap_mode="r")[sl]
    Mx = np.concatenate([T66, NC], 1).astype(np.float32)
    Mn, S["m"] = rstd(Mx, None if fit else S["m"]); NCs = Mn[:, 66:77]; Rb = []
    if img_ctx:
        from t90_group_tree import ctx_feats, image_rel
        w = np.clip(softmax(base)[:, :BG].sum(1), 1e-3, None)
        dl, q = rel_in_image(K, Mx, w); dn, S["d"] = rstd(dl, None if fit else S["d"])
        Mn = np.concatenate(([] if m_rel else [Mn]) + [dn, np.nan_to_num(q - 0.5, nan=0.0)], 1).astype(np.float32)   # --m_rel: bỏ phần tuyệt đối
        if a_src == "cellpose":
            A = ctx_feats(K, np.load(D / "morph.npy", mmap_mode="r")[sl].astype(np.float32))
        else:                                                                 # T165: A từ NuClick tại các nút (bỏ CellposeSAM)
            wA = w if a_src == "nuclick" else w * nuc_conf(Mx[:, 66:77], np.load(D / "nc_tgt.npy", mmap_mode="r")[sl] if fit else None, S, fit)
            A = a_nuclick(K, Mx[:, 66:77], wA)
        Rv, _, _ = image_rel(K, base, Zp)
        X, S["r"] = rstd(np.concatenate([Rv, A], 1), None if fit else S["r"]); Rb.append(X)
    if rings:
        Rg = np.zeros((len(K), 36), np.float32); XY = K[["x", "y"]].to_numpy(np.float32)
        for _, idx in K.groupby("image_filename", sort=False).indices.items():
            Rg[idx] = ring_hist(XY[idx], base[idx])
        Rb.append(Rg)
    R = np.concatenate(Rb, 1).astype(np.float32) if Rb else None
    return Mn, NCs, R, S


# Tắt một nhánh bằng cách đưa vào số 0 (ablation).
def drop_branches(br, Z, M, R):
    """Bỏ nhánh (đặt đầu vào = 0 -> Linear chỉ còn bias, nhánh không mang thông tin): z = Linear(z), m = Linear(M) (qua cổng), r = ngữ cảnh ảnh.
    Confidence / cổng KHÔNG đổi (đầu vào riêng: NuClick + det)."""
    br = set(br)
    Z = Z if "z" in br else np.zeros_like(Z)
    M = M if "m" in br else np.zeros_like(M)
    R = R if (R is None or "r" in br) else np.zeros_like(R)
    return Z, M, R


# Chỉ giữ một phần nhánh R (ablation).
def keep_r_parts(R, parts, dz, nv):
    """T162 --r_parts: trong nhánh r chỉ giữ phần được chọn (bỏ = 0, như drop_branches).
    Thứ tự cột R (img_ctx): z (z PCA − TB ảnh, dz) | v (log p v5 − TB ảnh, nv) | a (A của v6 = hình thái / mật độ nhân CellposeSAM so với ảnh, 5)."""
    if R is None or set("zva") <= set(parts):
        return R
    R = R.copy(); cuts = {"z": (0, dz), "v": (dz, dz + nv), "a": (dz + nv, dz + nv + 5)}
    for k, (i, j) in cuts.items():
        if k not in parts:
            R[:, i:j] = 0
    return R


# Ý kiến của v5 dùng làm đầu vào.
def v5_in_feats(B):
    """T156h --v5_in: ý kiến v5 làm ĐẦU VÀO (như nhóm 'v5' của v6): log p 9 lớp và log p(c | tb) 8 lớp, chặn [-12, 0], chia 4. Biến đổi cố định, không cần thống kê."""
    L = np.clip(B, -12, 0); P = softmax(B); cell = np.clip(P[:, :BG].sum(1, keepdims=True), 1e-8, None)
    Lc = np.clip(np.log(np.clip(P[:, :BG], 1e-12, None)) - np.log(cell), -12, 0)
    return (np.concatenate([L, Lc], 1) / 4.0).astype(np.float32)


# Nối ý kiến v5 vào nhánh R.
def add_v5(R, B):
    V = v5_in_feats(B)
    return V if R is None else np.concatenate([R, V], 1).astype(np.float32)


# Lưu thống kê chuẩn hoá.
def save_stats(path, S):
    np.savez(path, **{f"{k}_{i}": v[i] for k, v in S.items() for i in (0, 1)})


# Đọc thống kê chuẩn hoá.
def load_stats(path):
    st = np.load(path)
    if "med" in st:                                                           # bản cũ (T156b/c/d)
        return {"m": (st["med"], st["iqr"])}
    return {k: (st[f"{k}_0"], st[f"{k}_1"]) for k in {f.rsplit("_", 1)[0] for f in st.files}}


# Ghép: chia lớp theo head, xác suất 'là nền' giữ của v5.
def cls_mix(L, B):
    """'Chỉ đổi lớp' (như v6): p(c | tb) từ head, p_nền (plab) giữ của v5."""
    P5 = softmax(B); q = softmax(L[:, :N_CLS])
    return np.concatenate([(1 - P5[:, BG])[:, None] * q, P5[:, BG:BG + 1]], 1)


# In chẩn đoán độ chính xác phân lớp.
def cls_diag(L, Bh, yh):
    """Chẩn đoán phần 'lớp nào?' trên nút giữ lại. Trả: acc 8 lớp, macro-F1 (head / v5) trên nút CÓ NHÃN,
    TV = ½·Σ|q_head − q_v5| (head đổi phân bố lớp bao nhiêu, 0…1) trên nút NỀN và nút có nhãn."""
    lab = yh != BG; qh = softmax(L[:, :N_CLS]); q5 = softmax(Bh[:, :N_CLS]); tv = 0.5 * np.abs(qh - q5).sum(1)

    def f1(q):
        pr = q[lab].argmax(1); yy = yh[lab]; out = []
        for c in range(N_CLS):
            tp = ((pr == c) & (yy == c)).sum(); fp = ((pr == c) & (yy != c)).sum(); fn = ((pr != c) & (yy == c)).sum()
            if tp + fn:
                out.append(2 * tp / max(2 * tp + fp + fn, 1))
        return float(np.mean(out)), float((pr == yy).mean())
    (fh, ah), (f5, a5) = f1(qh), f1(q5)
    return dict(acc=ah, acc_v5=a5, f1=fh, f1_v5=f5, tv_bg=float(tv[~lab].mean()), tv_lab=float(tv[lab].mean()))


# Chẩn đoán trần có thể đạt (dùng nhãn thật).
def oracle_mix(L, Bh, yh):
    """CHẨN ĐOÁN (dùng nhãn, không dùng để chọn): head chỉ đổi lớp trên nút CÓ NHÃN THẬT, nút nền giữ nguyên v5.
    Nếu oracle > v5 mà 'chỉ lớp' < v5 -> Δ đang làm hỏng nút nền."""
    P = softmax(Bh).copy(); lab = yh != BG; P[lab] = cls_mix(L[lab], Bh[lab])
    return P


# Tần suất các lớp trong tập train.
def logprior_t(dev):
    ann = pd.read_csv(ANN_DIR / "train.csv"); c = np.bincount(ann["class"].astype(int), minlength=N_CLS).astype(float); p = c / c.sum()
    return torch.as_tensor(np.append(np.log(p), 0.0), dtype=torch.float32, device=dev)


# Chạy khối hiệu chỉnh theo từng lô.
def run_model(model, Z, M, NCs, C, R, B, lp, idx, dev, bs=4096):
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]; t = lambda x: None if x is None else torch.as_tensor(np.asarray(x[j], np.float32), device=dev)
            out.append(model(t(Z), t(M), t(NCs), t(C), t(R) if R is not None else None, t(B), lp)[0].float().cpu().numpy())
    model.train()
    return np.concatenate(out)


# Train khối hiệu chỉnh riêng (bản T156; bản cuối train chung trong t167).
def train(a, dev):
    D = root(a); K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum()); Kt = K.iloc[:nt].reset_index(drop=True)
    d = aligned(a.oof, Kt, ["train"]); B = joint_logp(d); C = conf_of(d) / 4
    if a.no_det:                                                              # bỏ logit det: điểm RT-DETR (nút train) và Co-DETR top1 (val/test) lệch thang đo
        C = C[:, :1]
    Z = np.load(D / "z_train.npy", mmap_mode="r")
    (D / a.tag).mkdir(parents=True, exist_ok=True)
    if a.pca:                                                                 # như v6: PCA không nhãn của z (1536 -> pca) để head không học thuộc
        fit_pca(Z, a.pca, D / a.tag / "pca.npz"); Z = apply_pca(Z, D / a.tag / "pca.npz")
    else:
        Z = np.asarray(Z).astype(np.float32)
    if a.img_ctx and not a.pca:
        raise SystemExit("--img_ctx cần --pca > 0 (R trừ trung bình ảnh trên z PCA, như v6)")
    if a.m_rel and not a.img_ctx:
        raise SystemExit("--m_rel cần --img_ctx")
    M, NCs, R, stats = feats(D, Kt, slice(0, nt), B, rings=a.rings, img_ctx=a.img_ctx, Zp=Z, m_rel=a.m_rel, a_src=a.a_src)
    Z, M, R = drop_branches(a.branches, Z, M, R)
    if a.r_parts != "zva" and (a.rings or not a.img_ctx):
        raise SystemExit("--r_parts cần --img_ctx và không --rings")
    R = keep_r_parts(R, a.r_parts, Z.shape[1], B.shape[1])
    if a.v5_in:                                                               # sau drop_branches: ý kiến v5 luôn được giữ
        R = add_v5(R, B)
    tg = np.nan_to_num(np.load(D / "nc_tgt.npy")[:nt], nan=0.0).astype(np.float32); Y = Kt.Y.to_numpy()
    save_stats(D / a.tag / "stats.npz", stats)
    cnt = np.bincount(Y, minlength=N_CLS + 1).astype(float); cw = torch.as_tensor((cnt.sum() / np.maximum(cnt, 1)) ** a.cw_pow, dtype=torch.float32, device=dev); cw = cw / cw.mean()
    lp = logprior_t(dev); ann = pd.read_csv(ANN_DIR / "train.csv")[["image_filename", "x", "y", "width", "height", "class"]]
    fold_img = Kt.fold.to_numpy(); RES.mkdir(parents=True, exist_ok=True); hist = []
    print(f"{nt} nút train | nền {cnt[BG] / cnt.sum():.1%} | z {Z.shape[1]} | hình thái (qua cổng) {M.shape[1]} | ngữ cảnh ảnh {0 if R is None else R.shape[1]} (img_ctx {a.img_ctx}) | nhánh {''.join(a.branches) or 'không'} | fuse {a.fuse} | rings {a.rings} | λ_c {a.conf_w} | λ_s {a.supcon} | pca {a.pca} | clip {a.clip} | lr {a.lr} | cw_pow {a.cw_pow} | m_rel {a.m_rel} | v5_in {a.v5_in} | kl {a.kl} | conf_pre {a.conf_pre} | r_parts {a.r_parts} | a_src {a.a_src}", flush=True)
    meta = dict(dz=Z.shape[1], dm=M.shape[1], dc=C.shape[1], dr=0 if R is None else R.shape[1], d=a.d, fuse=a.fuse, drop=a.drop, rings=a.rings, clip=a.clip, pca=a.pca, no_det=a.no_det, img_ctx=a.img_ctx, cls_only=a.cls_only, branches="".join(a.branches), m_rel=a.m_rel, v5_in=a.v5_in, r_parts=a.r_parts, a_src=a.a_src)
    for f in (a.folds or range(N_FOLDS)):
        torch.manual_seed(SEED + f); rng = np.random.default_rng(SEED + f)
        tr = np.flatnonzero(fold_img != f); ho = np.flatnonzero(fold_img == f)
        dh = d.iloc[ho].reset_index(drop=True); gts = ann[ann.image_filename.isin(set(dh.image_filename))]
        base_map = fold_map(dh, softmax(B[ho]), gts, a)
        model = AdvisorHead(**{k: meta[k] for k in ("dz", "dm", "dc", "dr", "d", "fuse", "drop", "clip")}).to(dev)
        Yh = Y[ho]; dg5 = cls_diag(B[ho], B[ho], Yh)
        print(f"\n== fold {f}: {len(tr)} nút train, {len(ho)} nút giữ lại ({(Yh != BG).sum()} có nhãn) | mAP v5 (cùng nút): {base_map:.4f} | v5 trên nút có nhãn: acc {dg5['acc']:.3f} F1 {dg5['f1']:.3f}", flush=True)
        t0 = time.time(); s3 = None
        ADJ = ("T_log", "beta", "b")
        if a.conf_pre:                                                        # T156h: Confidence học RIÊNG (chỉ BCE), rồi đóng băng ở giai đoạn 3
            for n_, p in model.named_parameters():
                p.requires_grad = n_.startswith("conf.")
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=a.wd)
            for ep in range(a.conf_pre):
                perm = rng.permutation(tr)
                for i in range(0, len(perm), a.bs):
                    j = perm[i:i + a.bs]; t = lambda x: torch.as_tensor(np.asarray(x[j], np.float32), device=dev)
                    chat = model.conf(torch.cat([t(NCs), t(C)], 1)).squeeze(1); loss = F.binary_cross_entropy_with_logits(chat, t(tg))
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                with torch.no_grad():
                    j = ho; t = lambda x: torch.as_tensor(np.asarray(x[j], np.float32), device=dev)
                    ch = torch.sigmoid(model.conf(torch.cat([t(NCs), t(C)], 1)).squeeze(1)).cpu().numpy()
                print(f"   [2c: Confidence riêng] epoch {ep + 1}/{a.conf_pre} | corr(ĉ, c) giữ lại {np.corrcoef(ch, tg[ho])[0, 1]:.3f} ({time.time() - t0:.0f}s)", flush=True)
        for stage, ep_n, params in (("3: hợp nhất + Confidence", a.epochs, None), ("4: điều chỉnh phân bố", a.epochs_adj, list(ADJ))):
            best = -1.0                                                       # chọn epoch tốt nhất TRONG từng giai đoạn (không lùi về v5 gốc) -> đo đúng pipeline của thầy
            if stage.startswith("4"):
                model.load_state_dict(torch.load(D / a.tag / f"fold{f}_s3.pt", weights_only=False)["state"])
            for n_, p in model.named_parameters():                         # giai đoạn 3: mọi khối + nhiệt độ T (--joint_T); giai đoạn 4: chỉ T, β, b
                p.requires_grad = (n_ not in ADJ or (a.joint_T and n_ == "T_log")) if params is None else n_ in params
                if a.conf_pre and n_.startswith("conf."):
                    p.requires_grad = False
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr if params is None else a.lr_adj, weight_decay=a.wd if params is None else 0.0)
            for ep in range(ep_n):
                perm = rng.permutation(tr); tot = 0.0
                for i in range(0, len(perm), a.bs):
                    j = perm[i:i + a.bs]; t = lambda x: torch.as_tensor(np.asarray(x[j], np.float32), device=dev)
                    adj, chat, g, e = model(t(Z), t(M), t(NCs), t(C), t(R) if R is not None else None, t(B), lp)
                    y = torch.as_tensor(Y[j], device=dev)
                    if a.cls_only:                                              # T156f: CE 8 lớp CHỈ trên nút có nhãn (p(c | tb)); Confidence / SupCon vẫn học trên mọi nút
                        lb = y != BG; loss = F.cross_entropy(adj[lb][:, :N_CLS], y[lb], weight=cw[:N_CLS]) if lb.any() else adj.sum() * 0
                    else:
                        loss = F.cross_entropy(adj, y, weight=cw)
                    if params is None:
                        loss = loss + (0.0 if a.conf_pre else a.conf_w * F.binary_cross_entropy_with_logits(chat, t(tg))) + (a.supcon * supcon(e, y) if a.supcon else 0.0)
                        if a.kl:                                                # T156h: KL(p_v5(c|tb) ‖ p_head(c|tb)) trên mọi nút
                            lq = F.log_softmax((t(B) + model._dl)[:, :N_CLS], 1); lp5 = F.log_softmax(t(B)[:, :N_CLS], 1)
                            loss = loss + a.kl * (lp5.exp() * (lp5 - lq)).sum(1).mean()
                    opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tot += float(loss) * len(j)
                Lh = run_model(model, Z, M, NCs, C, R, B, lp, ho, dev); mf = fold_map(dh, softmax(Lh), gts, a); mc = fold_map(dh, cls_mix(Lh, B[ho]), gts, a); star = ""
                m = mc if a.cls_only else mf                                    # chọn epoch theo đúng cách sẽ ghi file
                mo = fold_map(dh, oracle_mix(Lh, B[ho], Yh), gts, a); dg = cls_diag(Lh, B[ho], Yh)
                with torch.no_grad():
                    model.eval(); j = ho; t = lambda x: torch.as_tensor(np.asarray(x[j], np.float32), device=dev)
                    _, ch, gg, _ = model(t(Z), t(M), t(NCs), t(C), t(R) if R is not None else None, t(B), lp); model.train()
                ch, gg = torch.sigmoid(ch).cpu().numpy(), gg.cpu().numpy(); cr = np.corrcoef(ch, tg[ho])[0, 1]; lab = Y[ho] != BG
                hist.append(dict(fold=f, stage=stage[0], epoch=ep + 1, loss=tot / len(tr), map_holdout=m, map_full=mf, map_cls=mc, map_oracle=mo, map_v5=base_map, corr_c=cr, **dg))
                if m > best:
                    best, star = m, " *"; torch.save(dict(state=model.state_dict(), stage=int(stage[0]), epoch=ep + 1, map=m, **meta), D / a.tag / (f"fold{f}_s3.pt" if params is None else f"fold{f}.pt"))
                print(f"   [{stage}] epoch {ep + 1}/{ep_n} loss {tot / len(tr):.3f} | mAP giữ lại {m:.4f} ({m - base_map:+.4f}) [đủ {mf - base_map:+.4f} | chỉ lớp {mc - base_map:+.4f} | oracle {mo - base_map:+.4f}] | nút có nhãn: acc {dg['acc']:.3f} F1 {dg['f1']:.3f} | đổi lớp TV: nền {dg['tv_bg']:.2f} nhãn {dg['tv_lab']:.2f} | corr(ĉ, c) {cr:.3f}, cổng mở: nhãn {gg[lab].mean():.0%} nền {gg[~lab].mean():.0%} | θ {model.theta.item():.2f} T {torch.exp(model.T_log).item():.2f} β {model.beta.item():+.2f} ({time.time() - t0:.0f}s){star}", flush=True)
            if params is None:
                s3 = best
        ck = torch.load(D / a.tag / f"fold{f}.pt", weights_only=False); model.load_state_dict(ck["state"])
        with torch.no_grad():
            j = ho; t = lambda x: torch.as_tensor(np.asarray(x[j], np.float32), device=dev)
            _, chat, g, _ = model(t(Z), t(M), t(NCs), t(C), t(R) if R is not None else None, t(B), lp); chat, g = torch.sigmoid(chat).cpu().numpy(), g.cpu().numpy()
        corr = np.corrcoef(chat, tg[ho])[0, 1]; lab = Y[ho] != BG
        print(f"-> fold {f}: v5 {base_map:.4f} | sau giai đoạn 3 {s3:.4f} ({s3 - base_map:+.4f}) | sau giai đoạn 4 {best:.4f} ({best - base_map:+.4f}) | Confidence: corr(ĉ, c) {corr:.3f}, cổng mở {g.mean():.1%} (nút có nhãn {g[lab].mean():.1%}, nền {g[~lab].mean():.1%})", flush=True)
        pd.DataFrame(hist).to_csv(RES / f"{a.tag}_history.csv", index=False, float_format="%.4f")
    h = pd.DataFrame(hist)
    if len(h):
        for st_, nm in (("3", "giai đoạn 3 (khối của thầy)"), ("4", "giai đoạn 3 + 4 (đủ pipeline)")):
            b = h[h.stage == st_]; b = b.loc[b.groupby("fold").map_holdout.idxmax()]
            print(f"== {a.tag}: {nm}: mAP giữ lại TB {len(b)} fold  v5 {b.map_v5.mean():.4f} -> {b.map_holdout.mean():.4f} ({(b.map_holdout - b.map_v5).mean():+.4f}) | thắng {(b.map_holdout > b.map_v5).sum()}/{len(b)} fold", flush=True)


# Dự đoán.
def predict(a, dev):
    D = root(a); K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum()); Ke = K.iloc[nt:].reset_index(drop=True); splits = sorted(Ke.split.unique())
    lp = logprior_t(dev); Pj, n = np.zeros((len(Ke), N_CLS + 1)), 0
    for f in (a.folds or range(N_FOLDS)):
        ck = torch.load(D / a.tag / f"fold{f}.pt", map_location="cpu", weights_only=False)
        model = AdvisorHead(**{k: ck[k] for k in ("dz", "dm", "dc", "dr", "d", "fuse", "drop", "clip") if k in ck}).to(dev); model.load_state_dict(ck["state"])
        df = aligned(a.base_fold.format(f=f), Ke, splits); B = joint_logp(df); C = conf_of(df) / 4
        if ck.get("no_det"):
            C = C[:, :1]
        Ze = np.load(D / f"z_eval_f{f}.npy", mmap_mode="r")
        if ck.get("pca"):
            Ze = apply_pca(Ze, D / a.tag / "pca.npz")
        M, NCs, R, _ = feats(D, Ke, slice(nt, len(K)), B, load_stats(D / a.tag / "stats.npz"), ck["rings"], ck.get("img_ctx", False), Ze, ck.get("m_rel", False), ck.get("a_src", "cellpose"))
        Ze, M, R = drop_branches(ck.get("branches", "zmr"), np.asarray(Ze, np.float32), M, R)
        R = keep_r_parts(R, ck.get("r_parts", "zva"), Ze.shape[1], B.shape[1])
        if ck.get("v5_in"):
            R = add_v5(R, B)
        Lf = run_model(model, Ze, M, NCs, C, R, B, lp, np.arange(len(Ke)), dev)
        Pj += cls_mix(Lf, B) if ck.get("cls_only") else softmax(Lf); n += 1
        print(f"   fold {f}: giai đoạn {ck['stage']} epoch {ck.get('epoch', 0)} (mAP giữ lại {ck['map']:.4f})", flush=True)
    Pj /= n; co = bool(ck.get("cls_only"))
    full0 = pd.read_csv(WORK / "stage4" / f"pred_{a.base}.csv"); by = pd.Series(np.arange(len(Ke)), index=Ke.node_id.to_numpy())
    mem = pd.read_csv(D / "members.csv"); pos = pd.Series(np.arange(len(full0)), index=full0.node_id.to_numpy())
    ri = pos[mem.node_id.to_numpy()].to_numpy(); Q = Pj[by[mem.keeper.to_numpy()].to_numpy()]
    O = Q[:, :N_CLS].sum(1); P = Q[:, :N_CLS] / np.clip(O[:, None], 1e-8, None)
    cols = [f"logit_{c}" for c in range(N_CLS)]
    # biến thể chẩn đoán (--variants): "" = head đổi CẢ lớp p(c|tb) lẫn plab (= 1 − p_nền, thứ hạng tế bào/nền)
    #   _cls = CHỈ đổi lớp, plab giữ v5 (đúng cách v6 LightGBM ghi)  |  _obj = CHỈ đổi plab, lớp giữ v5
    for sfx, cls, obj in [("", True, not co)] + ([("_cls", True, False), ("_obj", False, True)] if a.variants else []):
        full = full0.copy()
        if cls:
            L = full[cols].to_numpy().copy(); L[ri] = np.log(P + 1e-8); full[cols] = L
        if obj:
            pl = full.plab.to_numpy().copy(); pl[ri] = O; full["plab"] = pl
        dst = WORK / "stage4" / f"pred_{a.name}{sfx}.csv"; full.to_csv(dst, index=False, float_format="%.5f")
        print(f"{len(ri)} detection cập nhật (lớp {'head' if cls else 'v5'}, plab {'head' if obj else 'v5'}) -> {dst}", flush=True)


# Đọc tham số dòng lệnh.
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("prep", "train", "predict"):
        s = sub.add_parser(nm); s.add_argument("--save", default="ms_bgT1"); s.add_argument("--folds", type=int, nargs="*", default=[])
        s.add_argument("--tag", default="adv_cat"); s.add_argument("--device", default="cuda"); s.add_argument("--alpha", type=float, default=1.25)
    sub.choices["prep"].add_argument("--bundle", required=True); sub.choices["prep"].add_argument("--scale", type=float, default=0.5)
    sub.choices["prep"].add_argument("--ref_px", type=float, default=33.0); sub.choices["prep"].add_argument("--workers", type=int, default=8)
    t = sub.choices["train"]; t.add_argument("--oof", default="MS_bg_oofall"); t.add_argument("--fuse", choices=["concat", "xattn"], default="concat")
    t.add_argument("--rings", action="store_true", help="thêm ngữ cảnh ảnh (vành khoảng cách, như t76) — KHÔNG có trong ý thầy, chỉ để so")
    t.add_argument("--img_ctx", action="store_true", help="T156e: NGỮ CẢNH ẢNH — Tier66/NuClick so với các nút cùng ảnh (qua cổng) + R/A của v6 (không qua cổng)")
    t.add_argument("--cls_only", action="store_true", help="T156f: head CHỈ phân lớp p(c | tb) (CE 8 lớp trên nút có nhãn), plab giữ v5 — vai trò như v6 LightGBM")
    t.add_argument("--branches", type=lambda s: list(s), default=list("zmr"), help="nhánh giữ lại: z (UNI2-h), m (Tier66/NuClick qua cổng), r (ngữ cảnh ảnh); vd 'zm', 'r', '' = không nhánh nào")
    t.add_argument("--m_rel", action="store_true", help="T156h: M qua cổng chỉ giữ phần so trong ảnh (bỏ Tier66/NuClick tuyệt đối)")
    t.add_argument("--v5_in", action="store_true", help="T156h: đưa log p v5 (9 + 8 lớp | tb) vào khối hợp nhất")
    t.add_argument("--kl", type=float, default=0.0, help="T156h: hệ số phạt KL(p_v5(c|tb) ‖ p_head(c|tb)) trên mọi nút")
    t.add_argument("--r_parts", default="zva", help="T162: phần giữ trong nhánh r: z (z − TB ảnh), v (log p v5 − TB ảnh), a (hình thái / mật độ nhân so với ảnh); vd 'a' = chỉ hình thái")
    t.add_argument("--a_src", choices=["cellpose", "nuclick", "nuclick_conf"], default="cellpose",
                   help="T165: A tính từ mọi nhân CellposeSAM (v6) | nhân NuClick tại các nút (trọng số p_tb) | như trên nhưng trọng số p_tb × Confidence trước")
    t.add_argument("--conf_pre", type=int, default=0, help="T156h: số epoch học Confidence riêng trước giai đoạn 3 (rồi đóng băng)")
    t.add_argument("--d", type=int, default=256); t.add_argument("--drop", type=float, default=0.3); t.add_argument("--wd", type=float, default=5e-2)
    t.add_argument("--pca", type=int, default=64, help="PCA z (0 = giữ 1536 chiều như T156 bản 1)"); t.add_argument("--clip", type=float, default=2.0, help="chặn |Δ logit| ≤ clip (0 = không chặn)")
    t.add_argument("--no_det", action="store_true", help="không đưa logit det vào head (thang điểm detector train ≠ val/test)")
    t.add_argument("--no_joint_T", dest="joint_T", action="store_false", help="giai đoạn 3 KHÔNG học nhiệt độ T")
    t.add_argument("--lr", type=float, default=3e-4); t.add_argument("--lr_adj", type=float, default=1e-2); t.add_argument("--bs", type=int, default=1024)
    t.add_argument("--epochs", type=int, default=8); t.add_argument("--epochs_adj", type=int, default=4); t.add_argument("--cw_pow", type=float, default=0.0)
    t.add_argument("--conf_w", type=float, default=0.5); t.add_argument("--supcon", type=float, default=0.1)
    p = sub.choices["predict"]; p.add_argument("--base", default="MS_bgT1"); p.add_argument("--base_fold", default="MS_bgT1_f{f}"); p.add_argument("--name", required=True)
    p.add_argument("--variants", action="store_true", help="ghi thêm <name>_cls (chỉ đổi lớp, plab v5) và <name>_obj (chỉ đổi plab, lớp v5)")
    a = ap.parse_args(); dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    {"prep": lambda: prep(a), "train": lambda: train(a, dev), "predict": lambda: predict(a, dev)}[a.cmd]()
