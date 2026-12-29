"""v6 · hướng 2 — HEAD 9 LỚP TRAIN BẰNG LOSS XẾP HẠNG (Smooth-AP, Brown et al., ECCV 2020) trên z ĐÓNG BĂNG của v5 (ms_bg). Chỉ dữ liệu RIVA.
Lý do: mAP chấm THỨ HẠNG trong từng lớp (conf = det^α · p(lớp | tế bào) · p_tế_bào = det^α · p_chung(lớp)), không chấm argmax.
Cross-entropy tối ưu xác suất từng mẫu; Smooth-AP tối ưu trực tiếp AP của xếp hạng log p_chung(c) giữa các mẫu trong batch
(tế bào thật lớp c phải đứng trên tế bào lớp khác VÀ detection nền).
  loss = CE mềm 9 lớp (y hệt t62 --bg / t65 'linear')  +  λ · (1 - Smooth-AP trung bình các lớp có mặt trong batch)
  Smooth-AP lớp c, mẫu dương i:  rank_all(i) = 1 + Σ_{j≠i} σ((s_j - s_i)/τ),  rank_dương(i) = 1 + Σ_{j dương, j≠i} σ((s_j - s_i)/τ),
                                   AP_c = trung bình_i rank_dương / rank_all ;  s = log p_chung(c) (log-softmax 9 lớp, cột c)
  Mẫu dương = điểm GT lớp c + mẫu mềm (detection gần GT) có q >= 0.5; còn lại (lớp khác, nền, mẫu mềm q thấp) là mẫu âm.
Batch lớn (--bs 1024) để xếp hạng có đủ ngữ cảnh; sampler như t65 (8 lớp đều nhau + --neg_frac nền).
Mọi biến thể (kể cả λ = 0 = CE thuần) chọn bước theo mAP~ trên fold giữ lại (OOF) -> so sánh công bằng; "orig" = head gốc của ms_bg.

Chạy (server; cần t65 feats của ms_bg):
  python -u src/ablation_study/t69_rank_head.py train --save ms_bg --lams 0 0.5 1 2
  # tích hợp vào mAP thật (chỉ khi train cho thấy λ > 0 hơn λ = 0 và orig):
  python -u src/ablation_study/t67_expert.py dump --save ms_bg --base MS_bg --splits val test --min_pg 0     # z cho MỌI nút val / test
  python -u src/ablation_study/t69_rank_head.py predict --save ms_bg --lam 1 --base MS_bg --name MS_bg_rank1
  python src/t51_submit.py --preds MS_bg_rank1 --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 0 1
Kết quả: <RIVA3_WORK>/t69/<save>_lam<λ>/fold{f}.pt, <RIVA3_OUT>/t69_rank_head/<save>_results.csv, <RIVA3_WORK>/stage4/pred_<name>.csv
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent / "ablation_study"))
from config import WORK, OUT, N_FOLDS, SEED, CLASSES                    # noqa: E402
from t65_text_head import LinearHead, soft_loss, evaluate, D_DIR as T65   # noqa: E402

N_CLS = len(CLASSES)
D_DIR, RES = WORK / "t69", OUT / "t69_rank_head"


def smooth_ap_loss(logit, y, q, tau):
    """1 - Smooth-AP trung bình các lớp có mẫu dương trong batch. Điểm xếp hạng = log p_chung(c)."""
    s = F.log_softmax(logit.float(), 1)[:, :N_CLS]
    pos_all = (y >= 0) & (q >= 0.5)
    aps = []
    for c in range(N_CLS):
        pos = pos_all & (y == c)
        if pos.sum() < 2:
            continue
        sc = s[:, c]
        d = (sc[None, :] - sc[pos][:, None]) / tau                        # (P, B): j vượt i bao nhiêu
        sig = torch.sigmoid(d)
        ip = torch.nonzero(pos, as_tuple=True)[0]
        sig = sig.clone(); sig[torch.arange(len(ip)), ip] = 0.0             # bỏ chính nó
        r_all = 1 + sig.sum(1)
        r_pos = 1 + sig[:, pos].sum(1)
        aps.append((r_pos / r_all).mean())
    return (1 - torch.stack(aps).mean()) if aps else logit.new_zeros(())


def make_pools(tab, tr, neg_frac, dev):
    lab, gid = tab.label.to_numpy()[tr], tab.gid.to_numpy()[tr]
    pools = []
    for c in list(range(N_CLS)) + [-1]:
        idx = np.flatnonzero(lab == c)
        if not len(idx):
            continue
        w = np.ones(len(idx)); soft = gid[idx] == -2
        if soft.any() and (~soft).any():
            w[soft] = (~soft).sum() / soft.sum()                           # tổng trọng số mẫu mềm = tổng trọng số điểm GT (như t65)
        pools.append((c, torch.as_tensor(idx, device=dev), torch.as_tensor(w / w.sum(), dtype=torch.float32, device=dev)))
    pc = torch.tensor([neg_frac if c < 0 else (1 - neg_frac) / (len(pools) - 1) for c, _, _ in pools], device=dev)
    return pools, pc


def train_one(Z, tab, tr, ho, lam, a, dev):
    torch.manual_seed(SEED)
    head = LinearHead(Z.shape[1]).to(dev)
    Zt = torch.as_tensor(Z[tr], dtype=torch.float32, device=dev)
    y = torch.as_tensor(tab.label.to_numpy()[tr], device=dev); q = torch.as_tensor(tab.q.to_numpy(np.float32)[tr], device=dev)
    pools, pc = make_pools(tab, tr, a.neg_frac, dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    Zh = torch.as_tensor(Z[ho], dtype=torch.float32, device=dev)
    best, state, best_step = -1.0, None, 0
    for step in range(1, a.steps + 1):
        cls = torch.multinomial(pc, a.bs, replacement=True)
        b = torch.cat([pools[k][1][torch.multinomial(pools[k][2], int((cls == k).sum()), replacement=True)]
                       for k in range(len(pools)) if (cls == k).any()])
        lg = head(Zt[b])
        loss = soft_loss(lg, y[b], q[b])
        if lam:
            loss = loss + lam * smooth_ap_loss(lg, y[b], q[b], a.tau)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if step % a.eval_every == 0 or step == a.steps:
            head.eval()
            with torch.no_grad():
                m = evaluate(head(Zh).cpu().numpy(), tab.iloc[ho])
            if m["mAP_proxy"] > best:
                best, best_step, state = m["mAP_proxy"], step, {k: v.detach().clone() for k, v in head.state_dict().items()}
            head.train()
    head.load_state_dict(state); head.eval()
    return head, best_step


def cmd_train(a):
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    tab = pd.read_csv(T65 / f"{a.save}_table.csv")
    RES.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in (a.folds or range(N_FOLDS)):
        d = np.load(T65 / f"{a.save}_fold{f}.npz"); Z, L = d["Z"].astype(np.float32), d["L"]
        tr = np.flatnonzero((tab.fold >= 0) & (tab.fold != f)); ho = np.flatnonzero(tab.fold == f); va = np.flatnonzero(tab.fold == -1)
        if a.limit:
            rng = np.random.default_rng(SEED); tr = rng.choice(tr, min(len(tr), a.limit), replace=False)
        variants = [("orig", None)] + [(f"lam{lam:g}", lam) for lam in a.lams]
        for name, lam in variants:
            t0 = time.time()
            if lam is None:
                lg, step = {s: L[ix] for s, ix in (("holdout", ho), ("valRIVA", va))}, -1
            else:
                head, step = train_one(Z, tab, tr, ho, lam, a, dev)
                (D_DIR / f"{a.save}_{name}").mkdir(parents=True, exist_ok=True)
                torch.save(dict(state=head.state_dict(), D=Z.shape[1], lam=lam, step=step), D_DIR / f"{a.save}_{name}" / f"fold{f}.pt")
                with torch.no_grad():
                    lg = {s: head(torch.as_tensor(Z[ix], dtype=torch.float32, device=dev)).cpu().numpy() for s, ix in (("holdout", ho), ("valRIVA", va))}
            for split, x in lg.items():
                if len(x):
                    rows.append(dict(fold=f, variant=name, split=split, step=step, **evaluate(x, tab.iloc[ho if split == "holdout" else va])))
            h = next(r for r in rows[::-1] if r["split"] == "holdout" and r["variant"] == name)
            v = rows[-1]
            print(f"fold {f} {name:7s} | giữ lại mAP~ {h['mAP_proxy']:.4f} F1 {h['macro_f1']:.4f} | val RIVA mAP~ {v['mAP_proxy']:.4f} F1 {v['macro_f1']:.4f}"
                  f" AUC nền {v['auc_bg']:.3f} | AP HSIL {v['AP_HSIL']:.3f} ASCH {v['AP_ASCH']:.3f} SCC {v['AP_SCC']:.3f} LSIL {v['AP_LSIL']:.3f}"
                  f" (bước {step}, {time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows); df.to_csv(RES / f"{a.save}_results.csv", index=False, float_format="%.4f")
    cols = ["mAP_proxy", "macro_f1", "auc_bg"] + [f"AP_{c}" for c in CLASSES]
    pd.set_option("display.width", 250)
    for split in ("holdout", "valRIVA"):
        print(f"\n== TRUNG BÌNH {df.fold.nunique()} fold · {split} (mAP~ = trung bình AP xếp hạng p_chung(lớp) trên điểm GT + nền)")
        print(df[df.split == split].groupby("variant", sort=False)[cols].mean().round(4).to_string())
    print("->", RES / f"{a.save}_results.csv")


@torch.no_grad()
def cmd_predict(a):
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    nodes = pd.read_csv(WORK / "t67" / f"{a.save}_nodes.csv")
    base = pd.read_csv(WORK / "stage4" / f"pred_{a.base}.csv")
    tag = f"{a.save}_lam{a.lam:g}"
    Pj, n = np.zeros((len(nodes), N_CLS + 1)), 0
    for f in (a.folds or range(N_FOLDS)):
        ck = torch.load(D_DIR / tag / f"fold{f}.pt", map_location="cpu", weights_only=False)
        head = LinearHead(ck["D"]).to(dev).eval(); head.load_state_dict(ck["state"])
        Z = np.load(WORK / "t67" / f"{a.save}_nodes_fold{f}.npy", mmap_mode="r")
        for i in range(0, len(nodes), 8192):
            z = torch.as_tensor(np.asarray(Z[i:i + 8192]), dtype=torch.float32, device=dev)
            Pj[i:i + 8192] += torch.softmax(head(z).float(), 1).cpu().numpy()
        n += 1
    Pj /= n
    O = Pj[:, :N_CLS].sum(1); P = Pj[:, :N_CLS] / np.clip(O[:, None], 1e-8, None)
    pos = pd.Series(np.arange(len(base)), index=base.node_id.to_numpy())[nodes.node_id.to_numpy()].to_numpy()
    out = base.copy()
    L = out[[f"logit_{c}" for c in range(N_CLS)]].to_numpy().copy()
    L[pos] = np.log(P + 1e-8); out[[f"logit_{c}" for c in range(N_CLS)]] = L
    pl = out.plab.to_numpy().copy(); pl[pos] = O; out["plab"] = pl
    splits = base.split.to_numpy()[pos]
    n_miss = int(((~base.source_gt.astype(bool)) & base.split.isin(set(splits))).sum()) - len(pos)
    if n_miss > 0:
        print(f"CẢNH BÁO: {n_miss} nút không có z (dump với --min_pg 0 để phủ mọi nút) -> giữ xác suất v5 cho các nút đó")
    dst = WORK / "stage4" / f"pred_{a.name}.csv"; out.to_csv(dst, index=False, float_format="%.5f")
    print(f"{len(pos)} nút dùng head xếp hạng λ = {a.lam:g} ({n} fold) -> {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--save", default="ms_bg"); t.add_argument("--lams", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    t.add_argument("--tau", type=float, default=0.5, help="nhiệt độ sigmoid của Smooth-AP (trên thang log-xác suất)")
    t.add_argument("--steps", type=int, default=3000); t.add_argument("--bs", type=int, default=1024); t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--neg_frac", type=float, default=0.25); t.add_argument("--eval_every", type=int, default=250)
    t.add_argument("--folds", type=int, nargs="*", default=[]); t.add_argument("--device", default="cuda"); t.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("predict")
    p.add_argument("--save", default="ms_bg"); p.add_argument("--lam", type=float, required=True)
    p.add_argument("--base", default="MS_bg"); p.add_argument("--name", required=True)
    p.add_argument("--folds", type=int, nargs="*", default=[]); p.add_argument("--device", default="cuda")
    a = ap.parse_args()
    {"train": cmd_train, "predict": cmd_predict}[a.cmd](a)
