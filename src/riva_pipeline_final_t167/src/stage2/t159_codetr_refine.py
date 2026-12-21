"""T159 — Ý THẦY BẢN v3 (figure_advisor_idea_v3.png): Co-DETR làm GỐC, head chỉ SỬA điểm lớp của Co-DETR.

  s_c   = điểm lớp c của Co-DETR top1 (jht010312) tại nút (max trong FUSE_PX, như t147/t148 "D" = .2442 val)
  head  : ý kiến [logit s_c, s_c so với ảnh, log p v5] ‖ ngữ cảnh ảnh (log p v5 − TB ảnh, thành phần lớp ảnh, mật độ nhân, det so với ảnh)
          ‖ z − z̄ ảnh (UNI2-h LoRA v5, PCA 64) ‖ cổng g · Linear(Tier66 / NuClick SO VỚI CÙNG ẢNH)   ->  hợp nhất concat -> Δ_c (8, khởi tạo 0, |Δ| ≤ 2)
          Confidence ĉ (NuClick + det, p_tb) -> cổng g = σ((σ(ĉ) − θ)/0.05)
  điều chỉnh: s′_c = σ((logit s_c + Δ_c − b_c) / T_c)   ->   conf nộp = s′_c   (Δ = 0, T = 1, b = 0  ⇒  đúng bằng D)
  loss  : L_cls (BCE từng lớp; nút nền y_c = 0) + λ_Δ‖Δ‖² + λ_c BCE(ĉ, c) + λ_s L_SC
          L_SC: dương = CÙNG LỚP, KHÁC ẢNH; cặp dễ nhầm (LSIL↔HSIL, NILM↔INFL, ASCUS↔LSIL, ASCH↔HSIL, HSIL↔SCC) nặng ×(1+κ) ở mẫu số; hàng đợi
  giai đoạn 3: mọi khối trừ T_c, b_c | giai đoạn 4: chỉ T_c, b_c (đơn điệu trong từng lớp -> gần như không đổi mAP; giữ vì đúng sơ đồ của thầy)

DỮ LIỆU (hình f): Co-DETR đã học thuộc ảnh train (mAP train .35 ≫ val .24) -> s_c trên ảnh train là in-sample.
  Giai đoạn A (ảnh train, đã có): UNI2-h LoRA v5 5 fold (MS_bgT1), NuClick cố định.
  Giai đoạn B (script này): head học trên NÚT Co-DETR CỦA ẢNH VAL, 5 fold THEO ẢNH (học 4/5, đo 1/5) -> OOF toàn bộ val;
    test = trung bình mọi head (5 fold × số seed). Số epoch CỐ ĐỊNH (không chọn epoch trên phần đo).
  Mọi đầu vào của nút val đều out-of-sample: Co-DETR và UNI2-h v5 chưa thấy ảnh val. Chuẩn hoá / PCA: không nhãn, khớp trên nút val.
  KHÔNG LightGBM, KHÔNG T134 ở bất kỳ đâu.

Hai cách ghi file (cùng 1 head):
  keep = mỗi nút t76 một dòng / lớp, conf = s′_c, dedup 8          (mốc: D_keep = Δ 0)
  row  = như t148 D: mỗi detection Q′ = σ((logit Q_row + Δ_nút − b)/T), gộp 16 px, dedup 8   (mốc: D = .2442)

Chạy:  python -u src/stage2/t159_codetr_refine.py --tag base
       (dữ liệu: $RIVA3_WORK/t76/ms_bgT1/{keepers,members}.csv, z_eval_f0.npy, t66.npy, nc.npy, nc_tgt.npy, morph.npy; stage4/pred_MS_bgT1.csv; raw_top1cls.csv)
Ghi:   $RIVA3_OUT/t159_<tag>_{keep,row}/results_{val,final}.csv, $RIVA3_OUT/t159_<tag>/history.csv
"""
# THƯ VIỆN (mạng hiệu chỉnh điểm Co-DETR, thí nghiệm, bản cuối không dùng)
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

_S = Path(__file__).resolve().parents[1]
for _p in (_S, _S / "stage2", _S / "stage3", _S / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from config import WORK, OUT, ANN_DIR, CLASSES, images_of   # noqa: E402
from t51_submit import official_map, load_probs, make_rows, merge_groups   # noqa: E402
from t147_s1_diag import q_raw, V6   # noqa: E402
from t76_gnn_context import joint_logp, conf_of, aligned, softmax, fit_pca, apply_pca   # noqa: E402
from t156_advisor import rel_in_image, rstd, v5_in_feats   # noqa: E402
from t90_group_tree import ctx_feats, image_rel   # noqa: E402

N_CLS = len(CLASSES); BG = N_CLS; EPS = 1e-4
HARD = [("LSIL", "HSIL"), ("NILM", "INFL"), ("ASCUS", "LSIL"), ("ASCH", "HSIL"), ("HSIL", "SCC")]
GT_COLS = ["image_filename", "x", "y", "width", "height", "class"]


# Đổi sang logit.
def lgt(p):
    p = np.clip(p, EPS, 1 - EPS)
    return (np.log(p) - np.log1p(-p)).astype(np.float32)


# Tên slide.
def slide_of(name):
    """HSIL_18_13.png -> HSIL_18 ; ASCUS_3_patch06.png -> ASCUS_3."""
    return re.sub(r"_patch\d+\.png$|_\d+\.png$", "", name)


# Sigmoid.
def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------- dữ liệu ----------------
# Chuẩn bị dữ liệu.
def build(a):
    D = WORK / "t76" / a.save; K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum())
    Ke = K.iloc[nt:].reset_index(drop=True); sl = slice(nt, len(K)); n = len(Ke)
    val = (Ke.split == "val").to_numpy(); t0 = time.time()
    d = aligned(a.base, Ke, sorted(Ke.split.unique())); B = joint_logp(d); C = conf_of(d) / 4          # C = [logit p_tb v5, logit det Co-DETR] / 4
    raw = pd.read_csv(WORK / "raw_top1cls.csv"); S = q_raw(Ke, raw); Ls = lgt(S)
    print(f"[t159] {n} nút (val {val.sum()}, {Ke[val].image_filename.nunique()} ảnh | test {(~val).sum()}) | nút val có nhãn {(Ke.Y[val] != BG).mean():.1%} "
          f"| nút không có box Co-DETR trong bán kính: {(S.sum(1) == 0).mean():.1%} ({time.time() - t0:.0f}s)", flush=True)
    w = np.clip(softmax(B)[:, :BG].sum(1), 1e-3, None)                                                   # trọng số "trong ảnh" = p_tb v5 (như v6)
    # [5] ý kiến: Co-DETR (logit s_c, so với ảnh) + UNI2-h v5 (log p 9 lớp, log p(c | tb))
    dS, qS = rel_in_image(Ke, Ls, w)
    O = np.concatenate([np.clip(Ls, -9.3, 9.3) / 4, np.nan_to_num(dS) / 4, np.nan_to_num(qS - 0.5), v5_in_feats(B)], 1).astype(np.float32)
    # [3][4] z − z̄ ảnh (PCA không nhãn khớp trên nút val)
    Zr = np.load(D / f"z_eval_f{a.zfold}.npy", mmap_mode="r"); pdir = OUT / f"t159_{a.tag}"; pdir.mkdir(parents=True, exist_ok=True)
    fit_pca(np.asarray(Zr[np.flatnonzero(val)]), a.pca, pdir / "pca.npz"); Zp = apply_pca(Zr, pdir / "pca.npz")
    R, I, _ = image_rel(Ke, B, Zp)
    Z, _ = rstd(R[:, :a.pca], rstd(R[val, :a.pca])[1])
    # [6] ngữ cảnh ảnh: log p v5 − TB ảnh, thành phần lớp của ảnh, nhân so với ảnh / mật độ (A của v6), det Co-DETR so với ảnh
    A = ctx_feats(Ke, np.load(D / "morph.npy", mmap_mode="r")[sl].astype(np.float32))
    dD, qD = rel_in_image(Ke, C[:, 1:2] * 4, w)
    Rx = np.concatenate([R[:, a.pca:], I, A, dD, np.nan_to_num(qD - 0.5)], 1)
    X, _ = rstd(Rx, rstd(Rx[val])[1])
    # [8] hình thái / màu nhân SO VỚI CÙNG ẢNH (Tier66 Kong + NuClick), qua cổng
    Mx = np.concatenate([np.load(D / "t66.npy", mmap_mode="r")[sl], np.load(D / "nc.npy", mmap_mode="r")[sl]], 1).astype(np.float32)
    dM, qM = rel_in_image(Ke, Mx, w); dMn, _ = rstd(dM, rstd(dM[val])[1])
    M = np.concatenate([dMn, np.nan_to_num(qM - 0.5)], 1).astype(np.float32)
    NCs, _ = rstd(Mx[:, 66:77], rstd(Mx[val, 66:77])[1])
    tg = np.nan_to_num(np.load(D / "nc_tgt.npy")[sl], nan=0.0).astype(np.float32)
    for nm, flag, arr in (("z", a.no_z, Z), ("ctx", a.no_ctx, X), ("m", a.no_m, M), ("op", a.no_op, O)):
        if flag:
            arr[:] = 0.0
            print(f"   [ablation] bỏ nhánh {nm} (đầu vào = 0)", flush=True)
    print(f"   đầu vào: ý kiến {O.shape[1]} | z−z̄ {Z.shape[1]} | ngữ cảnh {X.shape[1]} | hình thái qua cổng {M.shape[1]} | Confidence {NCs.shape[1]}+{C.shape[1]} "
          f"| corr(ĉ mục tiêu) có trên {np.isfinite(np.load(D / 'nc_tgt.npy')[sl][val]).mean():.0%} nút val ({time.time() - t0:.0f}s)", flush=True)
    Y = Ke.Y.to_numpy().astype(np.int64); Y[~val] = BG
    return dict(D=D, Ke=Ke, val=val, S=S, Ls=Ls, O=O, Z=Z, X=X, M=M, NC=NCs, C=C.astype(np.float32), tg=tg, Y=Y,
                img=pd.factorize(Ke.image_filename)[0].astype(np.int64))


# ---------------- mô hình ----------------
# Mạng hiệu chỉnh.
class Refiner(nn.Module):
    def __init__(self, dz, dr, do, dm, dnc, dc, d=128, drop=0.3, clip=2.0):
        super().__init__()
        self.clip = clip
        self.z = nn.Sequential(nn.LayerNorm(dz), nn.Linear(dz, d), nn.GELU(), nn.Dropout(drop))           # [3][4] → h_z
        self.r = nn.Sequential(nn.LayerNorm(dr), nn.Linear(dr, d), nn.GELU(), nn.Dropout(drop))           # [6][12] → h_ctx
        self.m = nn.Linear(dm, d)                                                                         # [11] W_m
        self.conf = nn.Sequential(nn.Linear(dnc + dc, 64), nn.GELU(), nn.Linear(64, 1))                   # [9] Confidence
        self.theta = nn.Parameter(torch.tensor(0.5))                                                      # [10] ngưỡng cổng
        nin = 3 * d + do
        self.mix = nn.Sequential(nn.LayerNorm(nin), nn.Linear(nin, d), nn.GELU(), nn.Dropout(drop))       # [13] hợp nhất (concat)
        self.out = nn.Linear(d, N_CLS); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)    # [14] Δ_c, khởi tạo 0
        self.proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 64))                           # [17] projection cho L_SC
        self.T_log = nn.Parameter(torch.zeros(N_CLS)); self.b = nn.Parameter(torch.zeros(N_CLS))          # [15] điều chỉnh T_c, b_c

    def forward(self, z, r, o, m, nc, c, ls):
        chat = self.conf(torch.cat([nc, c], 1)).squeeze(1)
        g = torch.sigmoid((torch.sigmoid(chat) - self.theta) / 0.05)
        h = self.mix(torch.cat([self.r(r), self.z(z), g[:, None] * self.m(m), o], 1))
        dl = self.out(h)
        if self.clip:
            dl = self.clip * torch.tanh(dl / self.clip)
        return (ls + dl - self.b) / torch.exp(self.T_log), dl, chat, g, F.normalize(self.proj(h), dim=1)


# Trọng số cặp lớp hay nhầm.
def hard_mat(kappa, dev):
    H = torch.ones(N_CLS + 1, N_CLS + 1, device=dev)
    for u, v in HARD:
        i, j = CLASSES.index(u), CLASSES.index(v); H[i, j] = H[j, i] = 1.0 + kappa
    return H.log()


# SupCon theo lớp.
def supcon_q(e, y, im, qe, qy, qi, logH, t):
    """[18] L_SC theo lớp: neo = nút có nhãn; dương = cùng lớp KHÁC ảnh; cùng lớp cùng ảnh (kể cả chính nó) bị loại khỏi cả tử lẫn mẫu;
    nút nền chỉ làm âm; cặp lớp dễ nhầm nặng (1+κ) ở mẫu số. Ứng viên = batch + hàng đợi [19]."""
    lab = y != BG
    if not lab.any():
        return e.new_zeros(())
    E = torch.cat([e, qe]); Yc = torch.cat([y, qy]); Ic = torch.cat([im, qi])
    ya, ia = y[lab], im[lab]
    s = e[lab] @ E.t() / t
    excl = (ia[:, None] == Ic[None]) & (ya[:, None] == Yc[None])
    pos = (ya[:, None] == Yc[None]) & (ia[:, None] != Ic[None])
    s = s.masked_fill(excl, -1e4)
    lp = s - torch.logsumexp(s + logH[ya][:, Yc], 1, keepdim=True)
    k = pos.sum(1); ok = k > 0
    return -(lp * pos).sum(1)[ok].div(k[ok]).mean() if ok.any() else e.new_zeros(())


# Đưa dữ liệu lên GPU.
def tens(data, j, dev):
    return [torch.as_tensor(data[k][j], device=dev) for k in ("Z", "X", "O", "M", "NC", "C", "Ls")]


# Chạy mạng.
@torch.no_grad()
def infer(model, data, idx, dev, bs=8192):
    model.eval(); DL, CH, G = [], [], []
    for i in range(0, len(idx), bs):
        _, dl, ch, g, _ = model(*tens(data, idx[i:i + bs], dev)); DL.append(dl.float().cpu().numpy()); CH.append(torch.sigmoid(ch).cpu().numpy()); G.append(g.cpu().numpy())
    model.train()
    T = torch.exp(model.T_log).detach().cpu().numpy(); b = model.b.detach().cpu().numpy()
    return np.concatenate(DL), T, b, np.concatenate(CH), np.concatenate(G)


# ---------------- chấm ----------------
# Tạo dòng nộp.
def rows_keep(Kd, P):
    return make_rows(Kd.assign(det_score=1.0), P, 8, 1.0, 100, 0.0, 8)


# Tính mAP.
def mp(df, gt):
    return official_map(df[["image_filename", "x", "y", "width", "height", "conf", "class"]], gt)["map"]


# Độ chính xác trên tế bào có nhãn.
def acc_lab(P, Y):
    lab = Y != BG
    return float((P[lab].argmax(1) == Y[lab]).mean()) if lab.any() else float("nan")


# ---------------- train 5 fold theo ảnh trên val ----------------
# Train và chấm.
def run(a, dev):
    data = build(a); Ke, val, Y = data["Ke"], data["val"], data["Y"]; vi = np.flatnonzero(val); ti = np.flatnonzero(~val)
    gt_all = pd.read_csv(ANN_DIR / "val.csv")[GT_COLS]; imgs = np.array(sorted(Ke.image_filename[val].unique()))
    gt_of = lambda names: gt_all[gt_all.image_filename.isin(set(names))]
    S0 = sig(data["Ls"])
    m0 = mp(rows_keep(Ke.iloc[vi], S0[vi]), gt_of(imgs))
    print(f"   mốc D_keep (Δ = 0, mỗi nút t76 một dòng / lớp) val: {m0:.4f} | acc 8 lớp nút có nhãn (argmax s_c): {acc_lab(S0[vi], Y[vi]):.3f}", flush=True)
    dims = dict(dz=data["Z"].shape[1], dr=data["X"].shape[1], do=data["O"].shape[1], dm=data["M"].shape[1], dnc=data["NC"].shape[1], dc=data["C"].shape[1])
    logH = hard_mat(a.kappa, dev); Yoh = np.eye(N_CLS + 1, dtype=np.float32)[Y][:, :N_CLS]
    seeds = a.seeds; nS = len(seeds)
    DLo = np.zeros((nS, len(Ke), N_CLS), np.float32); To = np.ones((nS, len(Ke), N_CLS), np.float32); bo = np.zeros((nS, len(Ke), N_CLS), np.float32)
    DLt, Tt, bt = [], [], []; hist = []; t0 = time.time(); ckd = data["D"] / f"t159_{a.tag}"; ckd.mkdir(parents=True, exist_ok=True)
    for si, sd in enumerate(seeds):
        perm_img = np.random.default_rng(sd).permutation(imgs)
        if a.group == "slide":                                                # fold theo SLIDE (tên ảnh = <chẩn đoán>_<slide>_<patch>): patch cùng slide không nằm ở cả 2 phía
            sl = pd.Series([slide_of(x) for x in perm_img], index=perm_img); load = np.zeros(5); fs = {}
            for g in sorted(sl.unique(), key=lambda g: -(sl == g).sum()):       # slide lớn trước, vào fold đang ít patch nhất
                k = int(np.argmin(load)); fs[g] = k; load[k] += (sl == g).sum()
            fold_of = {f: fs[sl[f]] for f in perm_img}
            if si == 0:
                print(f"   fold theo slide: {sl.nunique()} slide, patch / fold {load.astype(int).tolist()}", flush=True)
        else:
            fold_of = {f: k % 5 for k, f in enumerate(perm_img)}
        fv = Ke.image_filename.map(fold_of).to_numpy()
        for f in range(5):
            torch.manual_seed(1000 * sd + f); rng = np.random.default_rng(1000 * sd + f)
            tr = vi[fv[vi] != f]; ho = vi[fv[vi] == f]; gth = gt_of(perm_img[[fold_of[x] == f for x in perm_img]])
            mb = mp(rows_keep(Ke.iloc[ho], S0[ho]), gth)
            model = Refiner(**dims, d=a.d, drop=a.drop, clip=a.clip).to(dev)
            qe = torch.zeros(0, 64, device=dev); qy = torch.zeros(0, dtype=torch.long, device=dev); qi = torch.zeros(0, dtype=torch.long, device=dev)
            ADJ = ("T_log", "b")
            for stage, ep_n, lr in (("3", a.epochs, a.lr), ("4", a.epochs_adj, a.lr_adj)):
                for n_, p in model.named_parameters():
                    p.requires_grad = (n_ not in ADJ) if stage == "3" else (n_ in ADJ)
                opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=a.wd if stage == "3" else 0.0)
                for ep in range(ep_n):
                    pr = rng.permutation(tr); tot = np.zeros(5)
                    for i in range(0, len(pr), a.bs):
                        j = pr[i:i + a.bs]; Zt, Xt, Ot, Mt, NCt, Ct, Lt = tens(data, j, dev)
                        out, dl, chat, g, e = model(Zt, Xt, Ot, Mt, NCt, Ct, Lt)
                        yt = torch.as_tensor(Yoh[j], device=dev)
                        l_cls = F.binary_cross_entropy_with_logits(out, yt, reduction="none").sum(1).mean()
                        loss = l_cls; parts = [float(l_cls), 0.0, 0.0, 0.0]
                        if stage == "3":
                            y = torch.as_tensor(Y[j], device=dev); im = torch.as_tensor(data["img"][j], device=dev)
                            l_keep = (dl ** 2).sum(1).mean(); l_conf = F.binary_cross_entropy_with_logits(chat, torch.as_tensor(data["tg"][j], device=dev))
                            l_sc = supcon_q(e, y, im, qe, qy, qi, logH, a.temp) if a.supcon else e.new_zeros(())
                            loss = loss + a.lam_keep * l_keep + a.conf_w * l_conf + a.supcon * l_sc
                            parts[1:] = [float(l_keep), float(l_conf), float(l_sc)]
                            if a.supcon and a.queue:                                  # [19] hàng đợi: lấy ngẫu nhiên ≤ 256 nút / bước, ưu tiên nút có nhãn
                                with torch.no_grad():
                                    lab = torch.nonzero(y != BG).squeeze(1); bgn = torch.nonzero(y == BG).squeeze(1)
                                    pick = torch.cat([lab[torch.randperm(len(lab), device=dev)[:192]], bgn[torch.randperm(len(bgn), device=dev)[:64]]])
                                    qe = torch.cat([e[pick].detach(), qe])[:a.queue]; qy = torch.cat([y[pick], qy])[:a.queue]; qi = torch.cat([im[pick], qi])[:a.queue]
                        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                        tot += np.array([float(loss)] + parts) * len(j)
                    tot /= len(tr); last = ep == ep_n - 1
                    if last or (ep + 1) % a.eval_every == 0:                          # chỉ THEO DÕI (số epoch cố định, không chọn trên phần đo)
                        dlh, T, b, ch, gg = infer(model, data, ho, dev); Sh = sig((data["Ls"][ho] + dlh - b) / T)
                        mh = mp(rows_keep(Ke.iloc[ho], Sh), gth); lab = Y[ho] != BG
                        cr = np.corrcoef(ch, data["tg"][ho])[0, 1]
                        hist.append(dict(seed=sd, fold=f, stage=stage, epoch=ep + 1, loss=tot[0], l_cls=tot[1], l_keep=tot[2], l_conf=tot[3], l_sc=tot[4],
                                         map_base=mb, map=mh, acc_base=acc_lab(S0[ho], Y[ho]), acc=acc_lab(Sh, Y[ho]), dabs=float(np.abs(dlh).mean()),
                                         corr_c=cr, gate_lab=float(gg[lab].mean()), gate_bg=float(gg[~lab].mean())))
                        print(f"   s{sd} f{f} [gđ {stage}] ep {ep + 1}/{ep_n} loss {tot[0]:.3f} (cls {tot[1]:.3f} keep {tot[2]:.3f} conf {tot[3]:.3f} sc {tot[4]:.3f}) "
                              f"| mAP phần đo {mb:.4f} -> {mh:.4f} ({mh - mb:+.4f}) | acc nhãn {hist[-1]['acc_base']:.3f} -> {hist[-1]['acc']:.3f} | |Δ| {hist[-1]['dabs']:.2f} "
                              f"| corr(ĉ, c) {cr:.2f}, cổng mở nhãn {hist[-1]['gate_lab']:.0%} nền {hist[-1]['gate_bg']:.0%} | θ {model.theta.item():.2f} ({time.time() - t0:.0f}s)", flush=True)
            dlh, T, b, _, _ = infer(model, data, ho, dev); DLo[si, ho] = dlh; To[si, ho] = T; bo[si, ho] = b
            dlt, T, b, _, _ = infer(model, data, ti, dev); DLt.append(dlt); Tt.append(T); bt.append(b)
            torch.save(dict(state=model.state_dict(), dims=dims, args=vars(a)), ckd / f"s{sd}_f{f}.pt")
        pd.DataFrame(hist).to_csv(OUT / f"t159_{a.tag}" / "history.csv", index=False, float_format="%.4f")
        Sv = sig((data["Ls"][vi] + DLo[si, vi] - bo[si, vi]) / To[si, vi])
        print(f"== seed {sd}: OOF val (keep) {mp(rows_keep(Ke.iloc[vi], Sv), gt_of(imgs)):.4f} (mốc D_keep {m0:.4f})", flush=True)
    write(a, data, vi, ti, DLo, To, bo, np.stack(DLt), np.stack(Tt), np.stack(bt), m0, gt_of(imgs))


# Ghi file nộp.
def write(a, data, vi, ti, DLo, To, bo, DLt, Tt, bt, m0, gtv):
    Ke = data["Ke"]; names = set(images_of("final")); res = {}
    # keep: OOF val = TB các seed; test = TB mọi head
    Sv = sig((data["Ls"][vi][None] + DLo[:, vi] - bo[:, vi]) / To[:, vi]).mean(0)
    St = sig((data["Ls"][ti][None] + DLt - bt[:, None]) / Tt[:, None]).mean(0)
    res["keep"] = (rows_keep(Ke.iloc[vi], Sv), rows_keep(Ke.iloc[ti], St))
    # row: như t148 D trên mọi detection, Q′ = σ((logit Q + Δ_nút − b)/T) cho detection thuộc nhóm của nút
    base, _ = load_probs([V6]); raw = pd.read_csv(WORK / "raw_top1cls.csv"); Q = q_raw(base, raw)
    mem = pd.read_csv(data["D"] / "members.csv"); kpos = pd.Series(np.arange(len(Ke)), index=Ke.node_id.to_numpy())
    kmap = mem.set_index("node_id").keeper.map(kpos); kr = base.node_id.map(kmap).to_numpy(); has = ~np.isnan(kr); kr = np.where(has, kr, 0).astype(int)
    pos_v = pd.Series(np.arange(len(vi)), index=vi); pos_t = pd.Series(np.arange(len(ti)), index=ti)
    Q2 = Q.copy(); Lq = lgt(Q)
    for sp in ("val", "test"):
        k = (base.split == sp).to_numpy() & has
        if sp == "val":
            j = pos_v.reindex(kr[k]).to_numpy(); ok = ~np.isnan(j); j = j[ok].astype(int); r = np.flatnonzero(k)[ok]
            Q2[r] = sig((Lq[r][None] + DLo[:, vi][:, j] - bo[:, vi][:, j]) / To[:, vi][:, j]).mean(0)
        else:
            j = pos_t.reindex(kr[k]).to_numpy(); ok = ~np.isnan(j); j = j[ok].astype(int); r = np.flatnonzero(k)[ok]
            Q2[r] = sig((Lq[r][None] + DLt[:, j] - bt[:, None]) / Tt[:, None]).mean(0)
        print(f"   row {sp}: {len(r)}/{(base.split == sp).sum()} detection được sửa theo nút", flush=True)
    out = {}
    for sp in ("val", "test"):
        k = (base.split == sp).to_numpy(); b = base[k].reset_index(drop=True); keep, Mg = merge_groups(b, 16)
        bb = b.iloc[keep].reset_index(drop=True).assign(det_score=1.0)
        out[sp] = (make_rows(bb, Mg @ Q2[k], 8, 1.0, 100, 0.0, 8), make_rows(bb, Mg @ Q[k], 8, 1.0, 100, 0.0, 8))
    res["row"] = (out["val"][0], out["test"][0])
    md = mp(out["val"][1], gtv)
    print(f"\n== t159_{a.tag} | seeds {a.seeds} | OOF VAL (head học trên 4/5 ảnh val, đo 1/5, ghép lại):", flush=True)
    print(f"   keep: mốc D_keep {m0:.4f} -> head {mp(res['keep'][0], gtv):.4f}", flush=True)
    print(f"   row : mốc D      {md:.4f} -> head {mp(res['row'][0], gtv):.4f}   (D đã nộp final 0.20919; Co-DETR nộp thẳng 0.20934)", flush=True)
    for nm, (rv, rt) in res.items():
        d = OUT / f"t159_{a.tag}_{nm}"; d.mkdir(parents=True, exist_ok=True); rv.to_csv(d / "results_val.csv", index=False)
        sub = rt[rt.image_filename.isin(names)].reset_index(drop=True); sub.insert(0, "id", np.arange(len(sub))); sub.to_csv(d / "results_final.csv", index=False)
        print(f"-> {d / 'results_final.csv'}  ({sub.image_filename.nunique()} ảnh, {len(sub)} dòng)", flush=True)
    print(f"=== DONE t159 {a.tag}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--save", default="ms_bgT1"); ap.add_argument("--base", default="MS_bgT1")
    ap.add_argument("--zfold", type=int, default=0, help="bộ mã hoá UNI2-h fold nào cho z (z_eval_f<k>.npy)"); ap.add_argument("--pca", type=int, default=64)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--device", default="cuda")
    ap.add_argument("--d", type=int, default=128); ap.add_argument("--drop", type=float, default=0.3); ap.add_argument("--clip", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--wd", type=float, default=5e-2); ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--epochs_adj", type=int, default=2); ap.add_argument("--lr_adj", type=float, default=1e-2)
    ap.add_argument("--lam_keep", type=float, default=0.01, help="λ_Δ: phạt ‖Δ‖² (Δ chỉ đổi khi có bằng chứng)")
    ap.add_argument("--conf_w", type=float, default=0.5, help="λ_c: BCE(ĉ, c) Confidence"); ap.add_argument("--supcon", type=float, default=0.1, help="λ_s: L_SC (0 = tắt)")
    ap.add_argument("--kappa", type=float, default=1.0, help="cặp dễ nhầm nặng (1+κ) ở mẫu số L_SC"); ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--queue", type=int, default=4096); ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--group", choices=["image", "slide"], default="image", help="chia fold theo ảnh (T159 gốc, RÒ slide) hay theo slide")
    ap.add_argument("--no_z", action="store_true"); ap.add_argument("--no_ctx", action="store_true"); ap.add_argument("--no_m", action="store_true"); ap.add_argument("--no_op", action="store_true")
    a = ap.parse_args(); dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    run(a, dev)
