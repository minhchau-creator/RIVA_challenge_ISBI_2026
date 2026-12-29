"""T172 — "DỤNG CỤ" NÀO GIÚP TẦNG 2 PHÂN LOẠI TỐT HƠN?  (ablation từng nhánh, chấm RIÊNG tầng 2, không qua Co-DETR)

Vì sao cần thêm ngoài T169: T169 đo mAP cuối, ở đó ý kiến tầng 2 chỉ được cộng với w = 0,1 nên khác biệt giữa các nhánh bị pha loãng; val lại chỉ có 11 slide.
Ở đây: chỉ lấy NHÂN CÓ NHÃN, hỏi "đoán đúng lớp không?", trên slide mà mô hình chưa thấy (5 fold theo slide của ~100 slide train), lặp nhiều seed.

Phần 1 (saved): đọc các file dự đoán T169 đã có, chấm riêng tầng 2 trên val. Không train gì.
Phần 2 (cv)   : UNI2-h + LoRA + head v5 GIỮ NGUYÊN, chỉ học lại khối hiệu chỉnh (đúng cấu hình mrel_r_vk: M so trong ảnh, ý kiến v5, KL) với từng tổ hợp dụng cụ.
  Dụng cụ : tier66 (màu / kết cấu nhân)   nuclick (hình dạng nhân NuClick)   uni2rel (z UNI2-h − TB ảnh)   loprel (điểm lớp v5 − TB ảnh)   cellpose (kích thước, mật độ nhân)
  Cấu hình: v5        = chỉ head v5, không có khối hiệu chỉnh
            nen       = khối hiệu chỉnh KHÔNG dụng cụ nào (chỉ ý kiến v5)          -> mốc của "them"
            them_X    = nen + dụng cụ X                                            -> X có thêm được gì không?
            du        = đủ 5 dụng cụ                                               -> mốc của "bo"
            bo_X      = du bỏ X                                                    -> X có thay thế được không?
            chi_X     = CHỈ dụng cụ X, không có ý kiến v5                          -> bản thân X chứa bao nhiêu thông tin về lớp?
            them_gia  = nen + dụng cụ GIẢ (đủ 5 dụng cụ nhưng xáo trộn giữa các nhân) -> đối chứng: phải KHÔNG giúp
  Tắt một dụng cụ = đặt các cột của nó về 0 (như T169), kiến trúc / khởi tạo / thứ tự batch giữ nguyên giữa các cấu hình.
  Số epoch CỐ ĐỊNH (4, chọn trước từ T156h), không chọn epoch theo phần giữ lại -> không lạc quan giả.
Chỉ số chính: macro-AP 8 lớp trên nhân có nhãn (xếp hạng xác suất từng lớp, cùng tinh thần mAP). Phụ: độ chính xác, macro-F1, log-loss.
Khoảng tin cậy: bootstrap theo SLIDE, so cặp trên cùng slide, trung bình qua seed. 10 phép so sánh chính -> dấu ** chỉ khi khoảng 99,5 % (Bonferroni) cũng nằm một phía của 0.
Giới hạn: encoder đóng băng (T167 học chung cả LoRA); cổng Confidence luôn nhìn 11 số NuClick; nút train là nút của detector cũ, val là nút Co-DETR.

Chạy: bash scripts/experiments/run_t172.sh          (SMOKE=1 để thử nhanh)
"""
# THƯ VIỆN
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

_S = Path(__file__).resolve().parents[1]
for _p in (_S, _S / "stage3", _S / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from config import WORK, OUT, N_FOLDS, CLASSES, slide_of   # noqa: E402
from config import SEED   # noqa: E402
from stage2.stage_2a_uni2h_lora.prediction_files import BG, joint_logp, conf_of, aligned, norm_logp   # noqa: E402
from stage2.stage_2b_morphology.compute_morphology_features import branch_inputs_from_files   # noqa: E402
from stage2.stage_2c_probability_calibration.calibration_head import CalibrationHead, class_log_prior, v5_opinion   # noqa: E402
from stage3.train_end_to_end import supcon_with_queue   # noqa: E402

N = len(CLASSES); PCA = 64


# PCA không nhãn trên z cố định (lấy mẫu 40k nút), lưu mean + components để dùng lại.
def fit_pca(Z, n, path):
    from sklearn.decomposition import PCA as _PCA
    idx = np.sort(np.random.default_rng(SEED).choice(len(Z), min(40000, len(Z)), replace=False))
    p = _PCA(n, svd_solver="randomized", random_state=SEED).fit(np.asarray(Z[idx]).astype(np.float32))
    np.savez(path, mean=p.mean_, comps=p.components_); print(f"PCA {n} chiều, giữ {p.explained_variance_ratio_.sum():.1%} phương sai", flush=True)


def apply_pca(Z, path, bs=20000):
    pc = np.load(path); mu, W = pc["mean"], pc["comps"]
    return np.concatenate([(np.asarray(Z[i:i + bs]).astype(np.float32) - mu) @ W.T for i in range(0, len(Z), bs)]).astype(np.float32)
TOOLS = {"tier66": "Tier66 (màu, kết cấu nhân)", "nuclick": "NuClick (hình dạng nhân)", "uni2rel": "UNI2-h so trong ảnh", "loprel": "Điểm lớp so trong ảnh",
         "cellpose": "CellposeSAM (cỡ, mật độ)"}
T169 = ["noM", "noR", "noA", "noAdv", "noLoRA", "noKL", "noSupCon", "noConf", "noV5CE"]


# ================= chấm điểm =================
# Bộ chấm: độ chính xác phân lớp trên nhân có nhãn.
class Scorer:
    """Chấm nhiều mô hình trên CÙNG tập nhân; bootstrap theo slide, mọi mô hình dùng chung các lần bốc -> so cặp."""

    def __init__(self, y, slides, nboot, dev, seed=0):
        u, s = np.unique(slides, return_inverse=True); r = np.random.default_rng(seed)
        W = np.stack([np.bincount(r.integers(len(u), size=len(u)), minlength=len(u)) for _ in range(nboot)]) if nboot else np.zeros((0, len(u)))
        W = np.concatenate([np.ones((1, len(u))), W])[:, s]                                       # hàng 0 = dữ liệu gốc, các hàng sau = bốc lại slide
        self.W = torch.as_tensor(W, dtype=torch.float32, device=dev); self.y = torch.as_tensor(y, device=dev); self.dev, self.n_slide = dev, len(u)

    def __call__(self, P):
        """P (n, 8) -> dict chỉ số -> (1 + nboot,) ; ap_c -> (1 + nboot, 8)."""
        P = torch.as_tensor(np.asarray(P), dtype=torch.float32, device=self.dev); W, y = self.W, self.y; A = []
        for c in range(N):
            o = torch.argsort(-P[:, c], stable=True); w = W[:, o]; t = w * (y[o] == c)
            A.append((t * torch.cumsum(t, 1) / torch.cumsum(w, 1).clamp(min=1e-9)).sum(1) / t.sum(1))   # không có nhân lớp c trong lần bốc -> 0/0 = NaN, bỏ khỏi trung bình
        A = torch.stack(A, 1); pr = P.argmax(1); f1 = []
        for c in range(N):
            tp = (W * ((pr == c) & (y == c))).sum(1); d = (W * (pr == c)).sum(1) + (W * (y == c)).sum(1); f1.append(torch.where((W * (y == c)).sum(1) > 0, 2 * tp / d.clamp(min=1e-9), torch.nan))
        ll = -torch.log(P[torch.arange(len(y), device=self.dev), y].clamp(min=1e-7)); tot = W.sum(1)
        r = dict(ap=torch.nanmean(A, 1), acc=(W * (pr == y)).sum(1) / tot, f1=torch.nanmean(torch.stack(f1, 1), 1), ll=(W * ll).sum(1) / tot, ap_c=A)
        return {k: v.cpu().numpy() for k, v in r.items()}


# Trung bình nhiều seed.
def mean_seeds(scorer, Ps):
    """TB chỉ số qua seed (mỗi seed chấm riêng, KHÔNG gộp xác suất)."""
    R = [scorer(P) for P in Ps]; return {k: np.mean([r[k] for r in R], 0) for k in R[0]} | {"sd": float(np.std([r["ap"][0] for r in R]))}


# Chênh lệch giữa hai cấu hình, có khoảng tin cậy.
def delta(a, b, k="ap"):
    """a − b: (chênh, KTC95 dưới, trên, dấu). ** = KTC 99,5 % cũng không chứa 0; * = chỉ KTC 95 %."""
    d = a[k] - b[k]; bt = d[1:][np.isfinite(d[1:])]
    if len(bt) < 20:
        return d[0], np.nan, np.nan, ""
    lo, hi, l2, h2 = np.percentile(bt, [2.5, 97.5, 0.25, 99.75]); return d[0], lo, hi, "**" if l2 > 0 or h2 < 0 else ("*" if lo > 0 or hi < 0 else "")


# In một dòng bảng.
def line(nm, r, ref=None):
    s = f"   {nm:<30} AP {r['ap'][0]:.4f} | đúng {r['acc'][0]:.3f} | F1 {r['f1'][0]:.3f} | log-loss {r['ll'][0]:.3f}"
    if ref is not None:
        d, lo, hi, st = delta(r, ref); s += f" | ΔAP {d:+.4f} [{lo:+.4f}, {hi:+.4f}] {st}"
    return s


# ================= phần 1: dự đoán T169 đã lưu =================
# PHẦN 1: chấm riêng tầng 2 từ các file dự đoán đã có.
def part_saved(a, D, dev, od):
    K = pd.read_csv(D / "keepers.csv"); Ke = K[K.split != "train"].reset_index(drop=True); sp = sorted(Ke.split.unique()); m = ((Ke.split == "val") & (Ke.Y != BG)).to_numpy()
    sc = Scorer(Ke.Y.to_numpy()[m], Ke.image_filename[m].map(slide_of).to_numpy(), a.nboot, dev); R = {}
    print(f"\n=== PHẦN 1: mô hình T167 / T169 đã train, chấm RIÊNG tầng 2 trên val ({m.sum()} nhân có nhãn, {sc.n_slide} slide)", flush=True)
    for nm, f in [("full", "E2E_T167_FULL"), ("v5 fold 0 (điểm khởi đầu)", "MS_bgT1_f0")] + [(v, f"E2E_T169_{v}") for v in T169]:
        if not (WORK / "stage4" / f"pred_{f}.csv").exists():
            print(f"   {nm}: không có pred_{f}.csv, bỏ qua"); continue
        R[nm] = mean_seeds(sc, [np.exp(norm_logp(aligned(f, Ke, sp)))[m]])
    if "full" not in R:
        print("   thiếu bản đầy đủ để so -> bỏ phần 1"); return
    rows = []
    for nm, r in R.items():
        print(line(nm, r, None if nm == "full" else R["full"]), flush=True); d, lo, hi, st = delta(r, R["full"]); rows.append(dict(ten=nm, ap=r["ap"][0], acc=r["acc"][0], f1=r["f1"][0], logloss=r["ll"][0], d_ap=d, lo=lo, hi=hi, dau=st))
    pd.DataFrame(rows).to_csv(od / "phan1_t169_val.csv", index=False, float_format="%.5f"); print("   (ΔAP so với full; âm = bỏ đi thì kém hơn = thành phần đó CÓ ÍCH)", flush=True)


# ================= phần 2: kiểm định chéo theo slide =================
# Vị trí cột của từng 'dụng cụ' trong vector đầu vào.
def cols(dz):
    """Vị trí cột của từng dụng cụ: M = [chênh trung vị ảnh 77 | hạng trong ảnh 77], mỗi 77 = Tier66 66 + NuClick 11; R = [z 64 | log p 9 | A 5 | ý kiến v5 17]."""
    r = lambda i, j: list(range(i, j))
    return {"tier66": ("M", r(0, 66) + r(77, 143)), "nuclick": ("M", r(66, 77) + r(143, 154)), "uni2rel": ("R", r(0, dz)), "loprel": ("R", r(dz, dz + 9)), "cellpose": ("R", r(dz + 9, dz + 14))}


# Danh sách cấu hình: thêm / bỏ / chỉ từng dụng cụ.
def configs():
    T = list(TOOLS); c = {"nen": (set(), True, False), "du": (set(T), True, False), "them_gia": (set(T), True, True)}      # (dụng cụ, có ý kiến v5, xáo trộn)
    c |= {f"them_{t}": ({t}, True, False) for t in T}; c |= {f"bo_{t}": (set(T) - {t}, True, False) for t in T}; c |= {f"chi_{t}": ({t}, False, False) for t in T}; return c


# Che các dụng cụ không dùng bằng số 0.
def masked(X, use, v5, fake, dz, seed):
    """Đặt về 0 mọi cột không dùng. fake: xáo hàng của M và 78 cột đầu của R (giữ ý kiến v5 đúng nhân)."""
    M, R = X["M"].clone(), X["R"].clone(); nr = dz + 14
    if fake:
        g = torch.Generator().manual_seed(seed + 777); p = torch.randperm(len(M), generator=g).to(M.device); M, R[:, :nr] = M[p], R[p, :nr]
    for t, (w, j) in cols(dz).items():
        if t not in use:
            (M if w == "M" else R)[:, j] = 0
    if not v5:
        R[:, nr:] = 0
    return dict(X, M=M, R=R, B=X["B"] if v5 else torch.zeros_like(X["B"]))


# Chạy khối hiệu chỉnh để dự đoán.
@torch.no_grad()
def infer(net, X, idx, lp):
    net.eval(); out = []
    for j in idx.split(8192):
        out.append(net(X["M"][j], X["NC"][j], X["C"][j], X["R"][j], X["B"][j], lp)[0][:, :N].float().softmax(1))
    net.train(); return torch.cat(out).cpu().numpy()


# Train khối hiệu chỉnh.
def fit(X, tr, v5, a, lp, seed):
    """Học khối hiệu chỉnh như giai đoạn 3 của T156h: CE 8 lớp (nhân có nhãn) + 0,5 Confidence + 0,1 SupCon + 1 KL về v5; không giai đoạn 4."""
    torch.manual_seed(seed); dev = X["M"].device; g = torch.Generator().manual_seed(seed)
    net = CalibrationHead(PCA, X["M"].shape[1], X["C"].shape[1], X["R"].shape[1], d=256, fuse="concat", drop=0.3, clip=2.0 if v5 else 0.0).to(dev)   # chi_X: không có gốc v5 nên không chặn Δ
    net.prior_weight.requires_grad = net.class_bias.requires_grad = False; opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=3e-4, weight_decay=5e-2)
    for _ in range(a.epochs):
        for j in tr[torch.randperm(len(tr), generator=g).to(dev)].split(1024):
            y = X["Y"][j]; b = X["B"][j]; lb = y != BG
            if len(j) < 8 or not lb.any():
                continue
            adj, ch, _, e, delta = net(X["M"][j], X["NC"][j], X["C"][j], X["R"][j], b, lp)
            loss = F.cross_entropy(adj[lb][:, :N], y[lb]) + 0.5 * F.binary_cross_entropy_with_logits(ch, X["tg"][j]) + 0.1 * supcon_with_queue(e, y)
            if v5:
                l5 = F.log_softmax(b[:, :N], 1); loss = loss + (l5.exp() * (l5 - F.log_softmax((b + delta)[:, :N], 1))).sum(1).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return net


# Chuẩn bị dữ liệu cho phần 2.
def load_cv(a, D, dev):
    """Đặc trưng của nút train (mọi thứ OOF: slide giữ lại chưa từng được LoRA / head v5 của fold đó học) và nút val (5 bản, mỗi fold một bản v5)."""
    K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum()); Kt = K.iloc[:nt].reset_index(drop=True); t0 = time.time(); (D / "t172").mkdir(exist_ok=True)
    pc = D / "t172" / "pca.npz"; Z = np.load(D / "z_train.npy", mmap_mode="r")
    if not pc.exists():
        fit_pca(Z, PCA, pc)
    d = aligned(a.oof, Kt, ["train"]); B = joint_logp(d); Zp = apply_pca(Z, pc); M, NC, R, st = branch_inputs_from_files(D, Kt, slice(0, nt), B, Zp)
    T = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=dev); f32 = lambda x: T(np.asarray(x, np.float32))
    pack = lambda M, NC, R, B, d, Y, tg: dict(M=f32(M), NC=f32(NC), R=f32(np.concatenate([R, v5_opinion(B)], 1)), B=f32(B), C=f32(conf_of(d) / 4), Y=T(np.asarray(Y, np.int64)), tg=f32(tg))
    Xt = pack(M, NC, R, B, d, Kt.Y, np.nan_to_num(np.load(D / "nc_tgt.npy")[:nt], nan=0.0)); print(f"   đặc trưng nút train: {nt} nút, {(Kt.Y != BG).sum()} có nhãn ({time.time() - t0:.0f}s)", flush=True)
    Ke = K.iloc[nt:].reset_index(drop=True); sp = sorted(Ke.split.unique()); v = np.flatnonzero(Ke.split == "val"); Kv = Ke.iloc[v].reset_index(drop=True); Xv = []
    for f in range(N_FOLDS):
        dv = aligned(f"MS_bgT1_f{f}", Ke, sp).iloc[v].reset_index(drop=True); Bv = joint_logp(dv); Zv = apply_pca(np.load(D / f"z_eval_f{f}.npy", mmap_mode="r")[v], pc)
        Mv, NCv, Rv, _ = branch_inputs_from_files(D, Kv, nt + v, Bv, Zv, st); Xv.append(pack(Mv, NCv, Rv, Bv, dv, Kv.Y, np.zeros(len(v))))
        print(f"   đặc trưng nút val, bản fold {f} ({time.time() - t0:.0f}s)", flush=True)
    return Kt, Xt, Kv, Xv


# PHẦN 2: train 5 fold theo slide cho từng cấu hình.
def part_cv(a, D, dev, od):
    print("\n=== PHẦN 2: học lại khối hiệu chỉnh với từng tổ hợp dụng cụ, 5 fold theo slide", flush=True); Kt, Xt, Kv, Xv = load_cv(a, D, dev); lp = class_log_prior(dev)
    fold, lab = Kt.fold.to_numpy(), (Kt.Y != BG).to_numpy(); hv = torch.as_tensor(np.flatnonzero(Kv.Y != BG), device=dev); folds = [f for f in range(N_FOLDS) if (fold == f).any()]
    sl = Kt.image_filename.map(slide_of).to_numpy(); assert all(len(set(fold[sl == s])) == 1 for s in np.unique(sl)), "một slide nằm ở 2 fold -> rò rỉ"
    C = configs(); C = {k: v for k, v in C.items() if not a.only or k in a.only or k in ("nen", "du")}; tot = len(C) * a.seeds * len(folds); n = 0; t0 = time.time(); PT, PV = {}, {}
    print(f"   {len(C)} cấu hình x {a.seeds} seed x {len(folds)} fold = {tot} lần học, {a.epochs} epoch mỗi lần", flush=True)
    for c, (use, v5, fake) in C.items():
        PT[c], PV[c] = [], []
        for s in range(a.seeds):
            X = masked(Xt, use, v5, fake, PCA, s); pt = np.zeros((len(Kt), N), np.float32); pv = np.zeros((len(hv), N), np.float32)
            for f in folds:
                net = fit(X, torch.as_tensor(np.flatnonzero(fold != f), device=dev), v5, a, lp, 1000 * s + f); ho = np.flatnonzero((fold == f) & lab)
                pt[ho] = infer(net, X, torch.as_tensor(ho, device=dev), lp); pv += infer(net, masked(Xv[f], use, v5, fake, PCA, s), hv, lp) / len(folds); n += 1
            PT[c].append(pt[lab]); PV[c].append(pv)
        el = time.time() - t0; print(f"   [{n}/{tot}] {c:<13} xong | {el / 60:.1f} phút, còn ~{el / n * (tot - n) / 60:.0f} phút", flush=True)
    sT = Scorer(Kt.Y.to_numpy()[lab], sl[lab], a.nboot, dev); sV = Scorer(Kv.Y.to_numpy()[hv.cpu().numpy()], Kv.image_filename.map(slide_of).to_numpy()[hv.cpu().numpy()], a.nboot, dev)
    RT = {c: mean_seeds(sT, p) for c, p in PT.items()}; RV = {c: mean_seeds(sV, p) for c, p in PV.items()}
    q5 = lambda X, i: X["B"][i][:, :N].softmax(1).cpu().numpy(); RT["v5"] = mean_seeds(sT, [q5(Xt, torch.as_tensor(np.flatnonzero(lab), device=dev))]); RV["v5"] = mean_seeds(sV, [np.mean([q5(x, hv) for x in Xv], 0)])
    report(a, C, RT, RV, sT, sV, od)


# Viết báo cáo.
def report(a, C, RT, RV, sT, sV, od):
    ref = lambda c: "nen" if c.startswith("them_") else ("du" if c.startswith("bo_") else ("v5" if c in ("nen", "du") else None)); rows = []
    for tag, R, s in (("CV", RT, sT), ("val", RV, sV)):
        print(f"\n=== {tag}: {len(s.y)} nhân có nhãn, {s.n_slide} slide" + ("   <- KẾT QUẢ CHÍNH" if tag == "CV" else "   (ít slide, chỉ để đối chiếu)"), flush=True); print(line("v5 (chưa có khối hiệu chỉnh)", R["v5"]))
        for c in C:
            print(line(f"{c} (so {ref(c)})" if ref(c) else c, R[c], R[ref(c)] if ref(c) else None) + f" | lệch giữa seed {R[c]['sd']:.4f}", flush=True)
            d, lo, hi, st = delta(R[c], R[ref(c)]) if ref(c) else (np.nan, np.nan, np.nan, "")
            rows.append(dict(tap=tag, cau_hinh=c, so_voi=ref(c) or "", ap=R[c]["ap"][0], acc=R[c]["acc"][0], f1=R[c]["f1"][0], logloss=R[c]["ll"][0], d_ap=d, lo=lo, hi=hi, dau=st, sd_seed=R[c]["sd"], **{f"ap_{n}": R[c]["ap_c"][0, i] for i, n in enumerate(CLASSES)}))
    pd.DataFrame(rows).to_csv(od / "phan2_cau_hinh.csv", index=False, float_format="%.5f"); out = []
    print("\n=== BẢNG KẾT LUẬN (CV) — dán cho Claude\n" + f"{'dụng cụ':<30}{'một mình':>9}{'thêm vào ΔAP [KTC95]':>32}{'bỏ ra ΔAP [KTC95]':>32}{'val thêm':>10}{'val bỏ':>9}  kết luận")
    for t, nm in TOOLS.items():
        if f"them_{t}" not in C or f"bo_{t}" not in C:
            continue
        p, m = delta(RT[f"them_{t}"], RT["nen"]), delta(RT[f"bo_{t}"], RT["du"]); sure = lambda x, A, B: x[3] == "**" and abs(x[0]) >= 0.002 and abs(x[0]) > 2 * np.sqrt((A["sd"] ** 2 + B["sd"] ** 2) / a.seeds)   # đủ chắc, đủ lớn, vượt nhiễu seed
        sp, sm = sure(p, RT[f"them_{t}"], RT["nen"]), sure(m, RT[f"bo_{t}"], RT["du"]); up, need, bad = sp and p[0] > 0, sm and m[0] < 0, (sp and p[0] < 0) or (sm and m[0] > 0)
        kl = "thêm vào thì kém đi" if bad and not (up or need) else "CÓ ÍCH, không thay thế được" if up and need else "có ích, nhưng dụng cụ khác thay được" if up else "chỉ có ích khi đi cùng dụng cụ khác" if need else "chưa thấy tác dụng"
        alone = RT[f"chi_{t}"]["ap"][0] if f"chi_{t}" in RT else np.nan; g = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f},{x[2]:+.4f}]{x[3]:<2}"; dv = (delta(RV[f"them_{t}"], RV["nen"])[0], delta(RV[f"bo_{t}"], RV["du"])[0])
        print(f"{nm:<30}{alone:>9.4f}{g(p):>32}{g(m):>32}{dv[0]:>+10.4f}{dv[1]:>+9.4f}  {kl}"); out.append(dict(dung_cu=nm, ap_mot_minh=alone, them=p[0], them_lo=p[1], them_hi=p[2], them_dau=p[3], bo=m[0], bo_lo=m[1], bo_hi=m[2], bo_dau=m[3], val_them=dv[0], val_bo=dv[1], ket_luan=kl))
    pd.DataFrame(out).to_csv(od / "phan2_ket_luan.csv", index=False, float_format="%.5f"); pri = np.bincount(sT.y.cpu().numpy(), minlength=N) / len(sT.y); print(f"   (đoán mò: AP {pri[pri > 0].mean():.4f} | chỉ v5: {RT['v5']['ap'][0]:.4f} | ** = đứng vững cả khi tính đến 10 phép so sánh, * = chỉ ở mức 95 %, coi là gợi ý)\n   (kết luận chỉ dựa trên **, |ΔAP| >= 0,002 và vượt nhiễu giữa các seed; \"chưa thấy tác dụng\" KHÔNG có nghĩa là chắc chắn vô ích)")
    if "them_gia" in C:
        g = delta(RT["them_gia"], RT["nen"]); print(f"   đối chứng dụng cụ GIẢ: ΔAP {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}] " + ("!! giả mà cũng giúp -> phép đo có vấn đề, ĐỪNG dùng bảng trên" if g[3] and g[0] > 0 else "-> đạt (không giúp)"))
    print("\n=== THEO TỪNG LỚP (CV): ΔAP khi THÊM dụng cụ; * = KTC95 không chứa 0 (chỉ để gợi ý, 40 phép so sánh)\n" + " " * 30 + "".join(f"{c:>10}" for c in CLASSES))
    for t, nm in TOOLS.items():
        if f"them_{t}" in C:
            x = [delta(dict(k=RT[f"them_{t}"]["ap_c"][:, c]), dict(k=RT["nen"]["ap_c"][:, c]), "k") for c in range(N)]; print(f"{nm:<30}" + "".join(f"{v[0]:>+9.4f}{'*' if v[3] else ' '}" for v in x))
    print(f"\n-> {od}", flush=True)


# Chương trình chính.
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--save", default="ms_bgT1"); ap.add_argument("--oof", default="MS_bg_oofall"); ap.add_argument("--part", choices=["all", "saved", "cv"], default="all")
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--nboot", type=int, default=2000); ap.add_argument("--only", nargs="*", default=[], help="vd them_tier66 bo_tier66 (luôn kèm nen, du)")
    ap.add_argument("--device", default="cuda"); a = ap.parse_args(); dev = torch.device(a.device if torch.cuda.is_available() else "cpu"); od = OUT / "t172_branch_cls" / time.strftime("%m%d_%H%M%S"); od.mkdir(parents=True)
    D = WORK / "t76" / a.save; print(f"[t172] {D} | thiết bị {dev} | bootstrap {a.nboot}", flush=True)
    if a.part in ("all", "saved"):
        part_saved(a, D, dev, od)
    if a.part in ("all", "cv"):
        part_cv(a, D, dev, od)
    print("=== DONE t172", flush=True)


if __name__ == "__main__":
    main()
