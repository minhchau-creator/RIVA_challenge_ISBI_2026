"""HỌC ĐẦU-CUỐI TẦNG 2 (bản cuối T167): 2a UNI2-h + LoRA -> head v5 -> 2c khối hiệu chỉnh, MỘT vòng lặp, MỘT optimizer,
trên MỌI ảnh train; rồi dự đoán val / final và hợp nhất với Co-DETR -> file nộp.

  ảnh ─ crop 224 quanh nút ─► [2a] UNI2-h ❄ + LoRA ● ─► z (1536) ─► head v5 ● ─► B (log p 9 lớp)
                                                        │ PCA 64 ❄              │
                                                        ▼                       ▼
              [2b] hình thái ❄ (M, NC, A) + so trong ảnh (z_P − TB, log p − TB) ─► [2c] khối hiệu chỉnh ● ─► ℓ, ĉ, e, Δ
  loss = CE 8 lớp(ℓ) + 0,5 · BCE(ĉ, nhãn Confidence) + 0,1 · SupCon(e) + 1 · KL(v5 ban đầu ‖ B + Δ) + 0,5 · CE 9 lớp(B)
  một lệnh backward(): gradient đi qua khối hiệu chỉnh, head v5, vào tận LoRA. Co-DETR, NuClick, CellposeSAM, Tier66 cố định.

Vì một ảnh có tới 150 nút mà GPU 11 GB chỉ chạy được 8 crop có gradient mỗi batch, "TB ảnh" của z_P và log p lấy từ BỘ ĐỆM
mọi nút train (giá trị mới nhất của từng nút, cập nhật sau mỗi batch); khi đánh giá / dự đoán thì tính lại chính xác.
Khởi tạo: LoRA + head v5 từ checkpoint v5 fold init_fold; khối hiệu chỉnh mới với Δ = 0 -> bước 0 trùng hệt v5.

Lệnh:
  train   -> <WORK>/t76/<save>/<tag>/full_i<init>.pt (bản cuối, số bước cố định) và full_i<init>_bestval.pt (tham khảo)
  predict -> <OUT>/<name>_w<w>/results_val.csv, results_final.csv (FILE NỘP) và <WORK>/stage4/pred_<name>.csv
--ablate (thí nghiệm T169): tắt nhánh bằng cách đưa 0 vào cột: m = nhánh M, r = phần so trong ảnh của R, a = A.
Chạy:  python -u src/stage3/train_end_to_end.py train   --init_fold 0 --tag e2e_full
       python -u src/stage3/train_end_to_end.py predict --init_fold 0 --tag e2e_full --members full_i0 --name E2E_T167_FULL
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, SEED, ANN_DIR, images_of   # noqa: E402
from stage2.stage_2a_uni2h_lora.prediction_files import N_CLS, BG, aligned, node_dir, softmax   # noqa: E402
from stage2.data_preparation.datasets import NodeDataset, seed_worker   # noqa: E402
from stage2.stage_2a_uni2h_lora.frozen_uni2h_lora import AMP_DT, save_lora_weights   # noqa: E402
from stage2.stage_2a_uni2h_lora.uni2h_lora_classifier import build_from_checkpoint, encode_nodes, forward_crops   # noqa: E402
from stage2.stage_2b_morphology.compute_morphology_features import branch_inputs_from_files   # noqa: E402
from stage2.stage_2b_morphology.in_image_comparison import image_means_from_buffer   # noqa: E402
from stage2.stage_2c_probability_calibration.calibration_head import (OPINION_DIM, CalibrationHead, cell_logit, class_log_prior,   # noqa: E402
                                                                      compose_q, det_logit, head_inputs, run_head, v5_opinion)
from stage3.logit_fusion import SUBMISSION_COLS, codetr_class_scores, fuse_scores, submission_rows   # noqa: E402
from metric import official_map   # noqa: E402

RESULT_DIR = OUT / "t167_e2e"          # bảng lịch sử đánh giá <tag>_history.csv


# =============================================================================================
# 1. Thành phần phụ
# =============================================================================================
def apply_ablation(M, R, ablate, dz):
    """Đưa 0 vào cột của nhánh bị tắt (ablate ⊆ {m, r, a}). Nhận numpy hoặc torch."""
    if not ablate:
        return M, R
    keep_m = np.full(M.shape[1], 0.0 if "m" in ablate else 1.0, np.float32); keep_r = np.ones(R.shape[1], np.float32)
    if "r" in ablate:
        keep_r[:dz + 9] = 0
    if "a" in ablate:
        keep_r[dz + 9:dz + 14] = 0
    if torch.is_tensor(R):
        return M * torch.as_tensor(keep_m, device=M.device, dtype=M.dtype), R * torch.as_tensor(keep_r, device=R.device, dtype=R.dtype)
    return (M * keep_m).astype(np.float32), (R * keep_r).astype(np.float32)


def supcon_with_queue(e, y, queue_e=None, queue_y=None, t=0.1):
    """Supervised Contrastive: neo = nút có nhãn trong batch; dương = nút cùng lớp (trong batch + hàng đợi các batch trước);
    nút nền chỉ đóng vai âm. e đã chuẩn hoá; t = nhiệt độ."""
    E = torch.cat([e, queue_e]) if queue_e is not None else e
    Y = torch.cat([y, queue_y]) if queue_y is not None else y
    sim = e @ E.t() / t
    n = len(e); self_pair = torch.zeros_like(sim, dtype=torch.bool); self_pair[torch.arange(n), torch.arange(n)] = True
    sim = sim.masked_fill(self_pair, -1e4)
    positive = (y[:, None] == Y[None]) & ~self_pair & (y[:, None] != BG)
    log_prob = sim - torch.logsumexp(sim, 1, keepdim=True)
    n_pos = positive.sum(1); ok = n_pos > 0
    return -(log_prob * positive).sum(1)[ok].div(n_pos[ok]).mean() if ok.any() else sim.new_zeros(())


def codetr_eval_set(D, K, n_train, base, limit=0):
    """Nút val + test (phần sau phần train của keepers) và mọi thứ cố định để chấm / ghi file nộp.
    s = điểm lớp Co-DETR tại nút (raw_top1cls.csv), ldet = logit điểm detector (đầu vào Confidence). limit > 0: N ảnh đầu mỗi split."""
    Ke = K.iloc[n_train:].copy(); Ke["_row"] = np.arange(n_train, len(K)); Ke = Ke.reset_index(drop=True)
    splits = sorted(Ke.split.unique())
    if limit:
        keep = [n for s in splits for n in sorted(Ke.image_filename[Ke.split == s].unique())[:limit]]
        Ke = Ke[Ke.image_filename.isin(keep)].reset_index(drop=True)
    s = np.clip(codetr_class_scores(Ke, pd.read_csv(WORK / "raw_top1cls.csv")), 1e-4, 1 - 1e-4)
    val = (Ke.split == "val").to_numpy()
    gt = pd.read_csv(ANN_DIR / "val.csv")[SUBMISSION_COLS[:5] + ["class"]]; gt = gt[gt.image_filename.isin(set(Ke.image_filename[val]))]
    return dict(K=Ke, rows=Ke._row.to_numpy(), ldet=det_logit(aligned(base, Ke, splits).det_score.to_numpy(np.float64)), s=s, val=val,
                fin=Ke.image_filename.isin(set(images_of("final"))).to_numpy() & ~val, gt=gt)


def run_full_model(model, view, head, dz, pca_mu, pca_W, stats, E, idx, D, dev, log_prior, bs=64, desc="", ablate=""):
    """Cả tầng 2 (không gradient) cho các nút E['K'].iloc[idx] (phải gồm TRỌN ảnh, vì có đặc trưng so trong ảnh).
    Trả Q (len(idx), 9) = [p_tb · q | p_nền] và B (log p 9 lớp của head v5)."""
    nodes = E["K"].iloc[idx].reset_index(drop=True)
    Z, B = encode_nodes(model, nodes.image_filename.to_numpy(), nodes[["x", "y"]].to_numpy(np.float64), np.arange(len(nodes)), view, dev, bs, desc)   # 2a
    Zp = (Z.astype(np.float32) - pca_mu) @ pca_W.T
    M, NC, R78, _ = branch_inputs_from_files(D, nodes, E["rows"][idx], B, Zp, stats)                                                             # 2b
    R, C = head_inputs(R78, B, E["ldet"][idx])
    M, R = apply_ablation(M, R, ablate, dz)
    return compose_q(run_head(head, M, NC, C, R, B, log_prior, dev), B), B                                                                     # 2c


def fused_rows(E, idx, Q, w):
    """Hợp nhất với Co-DETR cho các nút idx (Q xếp theo idx) -> dòng file nộp."""
    return submission_rows(E["K"].iloc[idx], fuse_scores(E["s"][idx], Q[:, :N_CLS], w))


def val_map(E, Q_val, w):
    """mAP50-95 chính thức trên val (Q_val theo thứ tự np.flatnonzero(E['val']))."""
    if not len(E["gt"]):
        return float("nan")
    return official_map(fused_rows(E, np.flatnonzero(E["val"]), Q_val, w)[SUBMISSION_COLS], E["gt"])["map"]


# =============================================================================================
# 2. Huấn luyện đầu-cuối
# =============================================================================================
def train(a, dev):
    # Bước 0: nút train, nhãn, điểm detector, nhãn Confidence.
    D = node_dir(a.save); K = pd.read_csv(D / "keepers.csv")
    n_train = int((K.split == "train").sum()); Kt = K.iloc[:n_train].reset_index(drop=True)
    names, XY, Y, fold_img = Kt.image_filename.to_numpy(), Kt[["x", "y"]].to_numpy(np.float64), Kt.Y.to_numpy(), Kt.fold.to_numpy()
    if a.limit_images:                                                                # chạy thử: N ảnh đầu mỗi fold
        keep = set()
        for f in sorted(set(fold_img)):
            keep |= set(sorted(set(names[fold_img == f]))[:a.limit_images])
        U = np.flatnonzero(np.isin(names, list(keep)))
    else:
        U = np.arange(n_train)                                                        # U = các nút train được dùng
    ldet = det_logit(aligned(a.oof, Kt, ["train"]).det_score.to_numpy(np.float64))
    conf_target = np.nan_to_num(np.load(D / "nc_tgt.npy")[:n_train], nan=0.0).astype(np.float32)
    image_id = pd.factorize(names)[0]
    log_prior = class_log_prior(dev)
    f = a.init_fold; label = f"full_i{f}"; out_dir = D / a.tag
    if (out_dir / f"{label}.pt").exists() and not a.overwrite:
        raise SystemExit(f"LỖI: {out_dir / f'{label}.pt'} đã có — không ghi đè checkpoint cũ; đổi --tag (hoặc --overwrite cho bản chạy thử)")
    out_dir.mkdir(parents=True, exist_ok=True); RESULT_DIR.mkdir(parents=True, exist_ok=True); history = []
    E = codetr_eval_set(D, K, n_train, a.base, a.limit_images)
    print(f"[đầu-cuối] {len(U)} / {n_train} nút train ({len(set(names[U]))} ảnh) | khởi tạo v5 {a.enc} fold {f} | {a.steps} bước × bs {a.bs} × accum {a.accum} "
          f"| lr LoRA {a.lr_lora} head v5 {a.lr_v5} khối hiệu chỉnh {a.lr_head} | λ_c {a.conf_w} λ_s {a.supcon} λ_kl {a.kl} λ_v5 {a.v5_w} "
          f"| tắt nhánh [{a.ablate or '-'}] | theo dõi val: {int(E['val'].sum())} nút Co-DETR | {dev} {AMP_DT}", flush=True)
    torch.manual_seed(SEED + f); np.random.seed(SEED + f)

    # Bước 1: tầng 2a từ checkpoint v5.
    ck = torch.load(WORK / a.enc / f"fold{f}.pt", map_location="cpu", weights_only=False)
    backbone, model, view, enc_meta = build_from_checkpoint(ck, dev, train=True)

    # Bước 2: bộ đệm mọi nút train (z_P, B) + PCA 64 chiều cố định. Lưu cache để chạy lại không phải mã hoá lại.
    cache_path = out_dir / f"cache_f{f}{'_lim%d' % a.limit_images if a.limit_images else ''}.npz"
    if cache_path.exists():
        c = np.load(cache_path); Zc, Bc, pca_mu, pca_W = c["Zp"], c["B"], c["mu"], c["W"]; print(f"   bộ đệm: đọc {cache_path.name}", flush=True)
    else:
        Zr, Bu = encode_nodes(model, names, XY, U, view, dev, a.eval_bs, "bộ đệm")
        from sklearn.decomposition import PCA
        fit_rows = np.sort(np.random.default_rng(SEED).choice(len(U), min(40000, len(U)), replace=False))
        pca = PCA(a.pca, svd_solver="randomized", random_state=SEED).fit(Zr[fit_rows].astype(np.float32))
        pca_mu, pca_W = pca.mean_.astype(np.float32), pca.components_.astype(np.float32)                    # z_P = (z − mu) @ W.T
        Zc = np.zeros((n_train, a.pca), np.float32); Bc = np.zeros((n_train, N_CLS + 1), np.float32)
        for i in range(0, len(U), 20000):
            Zc[U[i:i + 20000]] = (Zr[i:i + 20000].astype(np.float32) - pca_mu) @ pca_W.T
        Bc[U] = Bu; del Zr
        np.savez(cache_path, Zp=Zc, B=Bc, mu=pca_mu, W=pca_W)
        print(f"   PCA {a.pca} chiều giữ {pca.explained_variance_ratio_.sum():.1%} phương sai -> {cache_path.name}", flush=True)
    B0 = Bc.copy()                                                                    # ý kiến v5 BAN ĐẦU (mốc của KL), không đổi

    # Bước 3: tầng 2b cố định. Từ R78 chỉ giữ A (5 cột cuối); 73 cột so trong ảnh tính lại 'sống' trong vòng lặp.
    Mu, NCu, Ru, stats = branch_inputs_from_files(D, Kt.iloc[U].reset_index(drop=True), U, Bc[U], Zc[U])
    dz = a.pca
    M = np.zeros((n_train, Mu.shape[1]), np.float32); NC = np.zeros((n_train, 11), np.float32); A = np.zeros((n_train, 5), np.float32)
    M[U], NC[U], A[U] = Mu, NCu, Ru[:, dz + 9:dz + 14]
    med_t = torch.as_tensor(stats["r"][0][:dz + 9], dtype=torch.float32, device=dev)  # trung vị / IQR của 73 cột so trong ảnh
    iqr_t = torch.as_tensor(stats["r"][1][:dz + 9], dtype=torch.float32, device=dev)
    pca_mu_t, pca_W_t = torch.as_tensor(pca_mu, device=dev), torch.as_tensor(pca_W, device=dev)

    # Bước 4: tầng 2c mới (Δ = 0).
    head_meta = dict(dz=dz, dm=M.shape[1], dc=2, dr=dz + 9 + 5 + OPINION_DIM, d=a.d, fuse="concat", drop=a.drop, clip=a.clip)
    head = CalibrationHead(**head_meta).to(dev)
    rows_of_image = pd.Series(image_id).groupby(image_id).indices

    def evaluate():
        """mAP val sau hợp nhất với Co-DETR: (cả mô hình, riêng head v5 hiện tại)."""
        Qv, Bv = run_full_model(model, view, head, dz, pca_mu, pca_W, stats, E, np.flatnonzero(E["val"]), D, dev, log_prior, a.eval_bs, ablate=a.ablate)
        return val_map(E, Qv, a.w), val_map(E, softmax(Bv), a.w)
    base_map, _ = evaluate()
    print(f"   mốc bước 0 (≡ v5 fold {f}, Δ = 0): val hợp nhất w {a.w:g} = {base_map:.4f}", flush=True)

    # Bước 5: lấy mẫu (75 % nút có nhãn, cân lớp ∝ số_nút^−0,5; 25 % nút nền), DataLoader, MỘT optimizer cho 3 khối.
    labeled = np.flatnonzero(Y[U] != BG); counts = np.bincount(Y[U][labeled], minlength=N_CLS).astype(float)
    w = np.zeros(n_train); w[U] = (1 - a.p_lab) / max((Y[U] == BG).sum(), 1)
    wl = counts[Y[U][labeled]] ** (-a.bal); w[U[labeled]] = a.p_lab * wl / wl.sum()
    loader = torch.utils.data.DataLoader(
        NodeDataset(names, XY, view, a.jitter), batch_size=a.bs, drop_last=True, num_workers=a.workers, worker_init_fn=seed_worker,
        sampler=torch.utils.data.WeightedRandomSampler(torch.as_tensor(w), a.steps * a.accum * a.bs, replacement=True, generator=torch.Generator().manual_seed(SEED + f)),
        pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0)
    groups = [dict(params=[p for p in backbone.parameters() if p.requires_grad], lr=a.lr_lora, weight_decay=1e-4),                                 # LoRA
              dict(params=[p for n, p in model.named_parameters() if not n.startswith("bb.") and p.requires_grad], lr=a.lr_v5, weight_decay=1e-4),   # head v5
              dict(params=list(head.parameters()), lr=a.lr_head, weight_decay=a.wd)]                                                               # khối hiệu chỉnh
    opt = torch.optim.AdamW(groups); warm = max(1, int(0.1 * a.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, a.steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda" and AMP_DT == torch.float16)
    queue_e = queue_y = None; best, step, t0 = base_map, 0, time.time()

    def checkpoint(step, m):
        return dict(lora=save_lora_weights(backbone), v5heads=model.head_state(), head=head.state_dict(), head_meta=head_meta, enc_meta=enc_meta,
                    pca_mu=pca_mu, pca_W=pca_W, stats=stats, step=step, map=m, base_map=base_map, init_fold=f, full=True, ablate=a.ablate, args=vars(a))
    run = dict(tot=0.0, ce=0.0, conf=0.0, sup=0.0, kl=0.0, v5=0.0); n_run = 0
    A_t, M_t, NC_t, ldet_t, target_t, Y_t, B0_t = (torch.as_tensor(np.array(x), device=dev) for x in (A, M, NC, ldet, conf_target, Y, B0))
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train(); head.train(); opt.zero_grad(set_to_none=True)

    # Bước 6: vòng lặp đầu-cuối (mỗi lượt 8 crop; accum = 4 lượt thì cập nhật trọng số 1 lần).
    for it, (x, j) in enumerate(loader, 1):
        x = x.to(dev, non_blocking=True); j = j.numpy(); jt = torch.as_tensor(j, device=dev)
        # (a) 2a: crop -> UNI2-h + LoRA -> z -> head v5 -> B  (CÓ gradient)
        z, B = forward_crops(model, x, dev)
        zP = (z - pca_mu_t) @ pca_W_t.t()
        # (b) 2b 'sống': so trong ảnh với TB ảnh từ bộ đệm
        mean_z, mean_L = image_means_from_buffer(Bc, Zc, rows_of_image, image_id[j])
        X73 = torch.cat([zP - torch.as_tensor(mean_z, device=dev), B.clamp(-12, 0) - torch.as_tensor(mean_L, device=dev)], 1)
        R = torch.cat([((X73 - med_t) / iqr_t).clamp(-5, 5), A_t[jt], v5_opinion(B)], 1)
        C = torch.stack([cell_logit(B), ldet_t[jt]], 1) / 4
        # (c) 2c: khối hiệu chỉnh
        Mj, R = apply_ablation(M_t[jt], R, a.ablate, dz)
        logits, conf_logit, _, e, delta = head(Mj, NC_t[jt], C, R, B, log_prior)
        # (d) 5 loss
        y = Y_t[jt]; lb = y != BG
        l_ce = F.cross_entropy(logits[lb][:, :N_CLS], y[lb]) if lb.any() else logits.sum() * 0          # phân loại 8 lớp, nút có nhãn
        l_conf = F.binary_cross_entropy_with_logits(conf_logit, target_t[jt])                            # Confidence ĉ khớp Dice NuClick
        l_sup = supcon_with_queue(e, y, queue_e, queue_y) if a.supcon else logits.new_zeros(())          # SupCon
        lq = F.log_softmax((B + delta)[:, :N_CLS], 1); l0 = F.log_softmax(B0_t[jt][:, :N_CLS], 1)
        l_kl = (l0.exp() * (l0 - lq)).sum(1).mean()                                                      # KL(v5 ban đầu ‖ B + Δ)
        l_v5 = F.nll_loss(B, y)                                                                          # CE 9 lớp trên head v5
        loss = l_ce + a.conf_w * l_conf + a.supcon * l_sup + a.kl * l_kl + a.v5_w * l_v5
        # (e) lan truyền ngược MỘT lần qua cả 3 khối; ghi bộ đệm + hàng đợi SupCon
        scaler.scale(loss / a.accum).backward()
        with torch.no_grad():
            Zc[j] = zP.detach().cpu().numpy(); Bc[j] = B.detach().cpu().numpy()
            queue_e = e.detach() if queue_e is None else torch.cat([queue_e, e.detach()])[-a.queue:]
            queue_y = y if queue_y is None else torch.cat([queue_y, y])[-a.queue:]
        for k, v in (("tot", loss), ("ce", l_ce), ("conf", l_conf), ("sup", l_sup), ("kl", l_kl), ("v5", l_v5)):
            run[k] += float(v)
        n_run += 1
        if it % a.accum:
            continue
        scaler.unscale_(opt)
        grad_norm = [float(torch.norm(torch.stack([p.grad.float().norm() for p in g["params"] if p.grad is not None]))) if any(p.grad is not None for p in g["params"]) else 0.0
                     for g in groups]                                                                    # ‖∇ LoRA‖ > 0: gradient đã tới backbone
        nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % a.log_every == 0 or step == 1:
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0
            print(f"   bước {step}/{a.steps} | loss {run['tot'] / n_run:.3f} (CE {run['ce'] / n_run:.3f} conf {run['conf'] / n_run:.3f} SupCon {run['sup'] / n_run:.3f} "
                  f"KL {run['kl'] / n_run:.3f} v5 {run['v5'] / n_run:.3f}) | ‖∇‖ LoRA {grad_norm[0]:.2e} head v5 {grad_norm[1]:.2e} khối hiệu chỉnh {grad_norm[2]:.2e} "
                  f"| T {torch.exp(head.log_temperature).item():.2f} θ {head.gate_threshold.item():.2f} | {(time.time() - t0) / 60:.1f} phút, GPU đỉnh {mem:.1f} GB", flush=True)
            run = {k: 0.0 for k in run}; n_run = 0
        stop = a.max_hours and (time.time() - t0) / 3600 > a.max_hours
        if step % a.eval_every == 0 or step == a.steps or stop:
            m, m5 = evaluate(); star = ""
            history.append(dict(run=label, fold=f, step=step, map_cls=m, map_v5now=m5, map_v5=base_map))
            if m > best:
                best, star = m, " *"
                torch.save(checkpoint(step, m), out_dir / f"{label}_bestval.pt")
            print(f"   [val] bước {step}: val hợp nhất w {a.w:g} = {m:.4f} ({m - base_map:+.4f} so bước 0) | riêng head v5 hiện tại {m5:.4f} "
                  f"({(time.time() - t0) / 60:.1f} phút){star}", flush=True)
            pd.DataFrame(history).to_csv(RESULT_DIR / f"{a.tag}_history.csv", index=False, float_format="%.4f")
        if step >= a.steps or stop:
            break

    # Bước 7: MODEL DÙNG THẬT = bản CUỐI (số bước cố định, không chọn theo val).
    torch.save(checkpoint(step, history[-1]["map_cls"] if history else -1.0), out_dir / f"{label}.pt")
    print(f"-> {out_dir / f'{label}.pt'} | bước 0 {base_map:.4f}" + (f" -> bản cuối (bước {step}) val {history[-1]['map_cls']:.4f}" if history else ""), flush=True)
    print("=== DONE train end-to-end", flush=True)


# =============================================================================================
# 3. Dự đoán + file nộp
# =============================================================================================
def load_trained(ck, dev):
    """Từ checkpoint đầu-cuối: tầng 2a (LoRA + head v5 đã học chung) và tầng 2c."""
    _, model, view, _ = build_from_checkpoint({**ck["enc_meta"], "lora": ck["lora"], "v5heads": ck["v5heads"]}, dev, train=False)
    head = CalibrationHead(**ck["head_meta"]).to(dev); head.load_state_dict(ck["head"])
    return model, view, head


def write_pred(D, Ke, Q, base, name):
    """pred_<name>.csv cùng khuôn pred_<base>.csv: mỗi detection thuộc nhóm của một nút nhận log q(c | tb) của nút đó; plab giữ nguyên."""
    full = pd.read_csv(WORK / "stage4" / f"pred_{base}.csv"); pos_of_node = pd.Series(np.arange(len(Ke)), index=Ke.node_id.to_numpy())
    members = pd.read_csv(D / "members.csv"); members = members[members.keeper.isin(set(Ke.node_id))]
    row_of = pd.Series(np.arange(len(full)), index=full.node_id.to_numpy())
    rows = row_of[members.node_id.to_numpy()].to_numpy(); Qm = Q[pos_of_node[members.keeper.to_numpy()].to_numpy()]
    P = Qm[:, :N_CLS] / np.clip(Qm[:, :N_CLS].sum(1, keepdims=True), 1e-8, None); cols = [f"logit_{c}" for c in range(N_CLS)]
    L = full[cols].to_numpy().copy(); L[rows] = np.log(P + 1e-8); full[cols] = L
    dst = WORK / "stage4" / f"pred_{name}.csv"; full.to_csv(dst, index=False, float_format="%.5f"); print(f"   {len(rows)} detection cập nhật -> {dst}", flush=True)


def predict(a, dev):
    out_dir = OUT / f"{a.name}_w{a.w:g}"
    if (out_dir / "results_final.csv").exists() and not a.overwrite:
        raise SystemExit(f"LỖI: {out_dir / 'results_final.csv'} đã có — không ghi đè file nộp cũ; đổi --name (hoặc --overwrite cho bản chạy thử)")
    D = node_dir(a.save); K = pd.read_csv(D / "keepers.csv"); n_train = int((K.split == "train").sum())
    E = codetr_eval_set(D, K, n_train, a.base, a.limit_images); log_prior = class_log_prior(dev)
    idx = np.arange(len(E["K"])); vi = np.flatnonzero(E["val"]); Qs = []
    for label in (a.members or [f"full_i{a.init_fold}"]):
        ck = torch.load(D / a.tag / f"{label}.pt", map_location="cpu", weights_only=False)
        model, view, head = load_trained(ck, dev)
        Q, B = run_full_model(model, view, head, ck["head_meta"]["dz"], ck["pca_mu"], ck["pca_W"], ck["stats"], E, idx, D, dev, log_prior, a.eval_bs,
                              f"predict {label}", ablate=ck.get("ablate", ""))
        Qs.append(Q)
        print(f"   {label}: bước {ck['step']} | {len(idx)} nút | val hợp nhất w {a.w:g}: cả mô hình {val_map(E, Q[vi], a.w):.4f}, riêng head v5 {val_map(E, softmax(B)[vi], a.w):.4f} "
              f"| đổi argmax lớp so head v5 {(Q[:, :N_CLS].argmax(1) != B[:, :N_CLS].argmax(1)).mean():.1%}", flush=True)
        del model, head; torch.cuda.empty_cache() if dev.type == "cuda" else None
    Q = sum(Qs) / len(Qs)
    print(f"[{a.name}] {len(Qs)} thành viên | val hợp nhất w {a.w:g} = {val_map(E, Q[vi], a.w):.4f}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for file_name, mask in (("results_val.csv", E["val"]), ("results_final.csv", E["fin"])):
        if not mask.any():
            print(f"   (không có ảnh cho {file_name})", flush=True); continue
        sub = fused_rows(E, np.flatnonzero(mask), Q[mask], a.w)[SUBMISSION_COLS].reset_index(drop=True); sub.insert(0, "id", np.arange(len(sub)))
        sub.to_csv(out_dir / file_name, index=False); print(f"   -> {out_dir / file_name} ({sub.image_filename.nunique()} ảnh, {len(sub)} dòng)", flush=True)
    if not a.limit_images:
        write_pred(D, E["K"], Q, a.base, a.name)
    print("=== DONE predict end-to-end", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "predict"):
        s = sub.add_parser(name)
        s.add_argument("--save", default="ms_bgT1", help="thư mục nút <WORK>/t76/<save> (keepers, members, morph, t66, nc)")
        s.add_argument("--tag", default="e2e_full"); s.add_argument("--init_fold", type=int, default=0, help="khởi tạo LoRA + head v5 từ v5 fold này")
        s.add_argument("--base", default="MS_bgT1", help="pred_<base>.csv: điểm detector Co-DETR của nút val / test (và khuôn file pred)")
        s.add_argument("--w", type=float, default=0.1, help="trọng số hợp nhất với Co-DETR (chọn trên val)")
        s.add_argument("--eval_bs", type=int, default=64); s.add_argument("--device", default="cuda")
        s.add_argument("--limit_images", type=int, default=0, help="chạy thử: N ảnh đầu mỗi fold (train) / mỗi split (val, test)")
        s.add_argument("--overwrite", action="store_true", help="cho phép ghi đè checkpoint / file nộp cùng tên (chỉ dùng cho bản chạy thử)")
    t = sub.choices["train"]
    t.add_argument("--enc", default="ms_bgT1", help="checkpoint v5 khởi tạo <WORK>/<enc>/fold{f}.pt")
    t.add_argument("--oof", default="MS_bg_oofall", help="pred_<oof>.csv: điểm detector của nút train")
    t.add_argument("--steps", type=int, default=1500); t.add_argument("--bs", type=int, default=8); t.add_argument("--accum", type=int, default=4)
    t.add_argument("--eval_every", type=int, default=300); t.add_argument("--log_every", type=int, default=25); t.add_argument("--workers", type=int, default=6)
    t.add_argument("--max_hours", type=float, default=0.0)
    t.add_argument("--lr_lora", type=float, default=1e-4); t.add_argument("--lr_v5", type=float, default=1e-4); t.add_argument("--lr_head", type=float, default=3e-4)
    t.add_argument("--wd", type=float, default=5e-2, help="weight decay của khối hiệu chỉnh")
    t.add_argument("--pca", type=int, default=64); t.add_argument("--d", type=int, default=256); t.add_argument("--drop", type=float, default=0.3)
    t.add_argument("--clip", type=float, default=2.0, help="chặn |Δ| ≤ clip")
    t.add_argument("--conf_w", type=float, default=0.5, help="λ_c Confidence"); t.add_argument("--supcon", type=float, default=0.1, help="λ_s SupCon")
    t.add_argument("--queue", type=int, default=1024, help="độ dài hàng đợi SupCon"); t.add_argument("--kl", type=float, default=1.0, help="λ_kl")
    t.add_argument("--v5_w", type=float, default=0.5, help="λ_v5 CE 9 lớp trên head v5")
    t.add_argument("--p_lab", type=float, default=0.75, help="tỉ lệ nút có nhãn trong batch"); t.add_argument("--bal", type=float, default=0.5, help="nút có nhãn ∝ (số nút của lớp)^−bal")
    t.add_argument("--jitter", type=float, default=0.1)
    t.add_argument("--ablate", default="", help="T169: tắt nhánh, ghép các chữ m, r, a (mặc định '' = đầy đủ)")
    p = sub.choices["predict"]; p.add_argument("--name", default="E2E_T167_FULL"); p.add_argument("--members", nargs="*", default=[])
    a = ap.parse_args()
    if a.cmd == "train" and set(a.ablate) - set("mra"):
        ap.error(f"--ablate chỉ gồm các chữ m, r, a (nhận: {a.ablate!r})")
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    train(a, dev) if a.cmd == "train" else predict(a, dev)
