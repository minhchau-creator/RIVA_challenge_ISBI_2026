"""NÚT VÀ ĐẶC TRƯNG CỦA NÚT (dùng chung cho tầng 2 và tầng hợp nhất).

Một nút = một điểm detector đề xuất là nhân (các điểm sát nhau đã gộp thành một).
File này gồm:
  1. gộp nút (select, prepare) và đọc dự đoán v5 (load_pred, aligned, joint_logp, norm_logp)
  2. xuất đặc trưng z của UNI2-h + LoRA cho mọi nút (dump)
  3. đặc trưng ngữ cảnh trong ảnh (ctx_feats, image_rel, ring_hist), PCA (fit_pca, apply_pca)
  4. điểm lớp của Co-DETR quanh nút (q_raw), chấm mAP theo fold (fold_map)

Chạy:  python -u src/stage2/t76_nodes.py dump --save ms_bgT1 --oof MS_bg_oofall --base MS_bgT1
Kết quả: <RIVA3_WORK>/t76/<save>/{keepers.csv, members.csv, z_train.npy, z_eval_f*.npy}
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from tqdm import tqdm

from config import WORK, OUT, N_FOLDS, SEED, CLASSES, FUSE_PX, FINAL_IMG_DIR, image_path, load_mask
from t51_submit import official_map, make_rows

N_CLS = len(CLASSES); BG = N_CLS; N = N_CLS
RES = OUT / "t76_gnn"                                                          # thư mục kết quả (giữ tên cũ cho khớp server)
RINGS = [(0, 75), (75, 150), (150, 300), (300, 600)]                          # vành khoảng cách (px)


# Thư mục làm việc của file này.
def root(a):
    return WORK / "t76" / a.save


# Đổi điểm thô của v5 thành log xác suất.
def norm_logp(d):
    L = d[[f"logit_{c}" for c in range(N_CLS)]].to_numpy(np.float32)
    return L - np.log(np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True)) - L.max(1, keepdims=True)


# Ghép thành xác suất 9 lớp: 8 lớp tế bào và 'nền'.
def joint_logp(d):
    """log p chung 9 lớp của v5: log p(c | tb) + log p_tb ; nền = log(1 - p_tb)."""
    pt = np.clip(d.plab.to_numpy(np.float32), 1e-6, 1 - 1e-6)
    return np.concatenate([norm_logp(d) + np.log(pt)[:, None], np.log1p(-pt)[:, None]], 1).astype(np.float32)


# GỘP NÚT: nhiều điểm sát nhau là cùng một nhân, giữ điểm tin cậy nhất làm đại diện.
def select(d, merge_px, max_nodes):
    """Gộp tham lam theo điểm det^1.25 · p_tb. Trả keeper (len(d)): vị trí dòng của nút đại diện, -1 = không vào đồ thị; và nhãn Y của nút."""
    det, pt = np.clip(d.det_score.to_numpy(), 1e-6, 1), np.clip(d.plab.to_numpy(), 1e-6, 1)
    score = det ** 1.25 * pt; XY = d[["x", "y"]].to_numpy(); keeper = np.full(len(d), -1, np.int64)
    for _, idx in d.groupby("image_filename", sort=False).indices.items():
        order = idx[np.argsort(-score[idx])]; tree = cKDTree(XY[order]); done = np.zeros(len(order), bool); nk = 0
        for p in range(len(order)):
            if done[p]:
                continue
            if nk >= max_nodes:
                break
            mem = [m for m in tree.query_ball_point(XY[order[p]], merge_px) if not done[m]]
            done[mem] = True; keeper[order[mem]] = order[p]; nk += 1
    y = d.y_label.to_numpy().astype(np.int64); Y = np.full(len(d), BG, np.int64)
    m = np.flatnonzero((y >= 0) & (keeper >= 0)); m = m[np.argsort(score[m])]
    for i in m:                                                               # thành viên điểm cao ghi đè; nút đã ghép GT giữ nhãn của chính nó (dưới)
        Y[keeper[i]] = y[i]
    own = m[keeper[m] == m]; Y[own] = y[own]
    return keeper, Y


# Lưu danh sách nút đại diện (keepers.csv).
def prepare(a):
    """Chọn nút -> keepers.csv (train trước, rồi val / test) + members.csv (detection val / test -> nút đại diện)."""
    D = root(a); D.mkdir(parents=True, exist_ok=True)
    dt = load_pred(a.oof, ["train"]); dt = dt[dt.det_score >= a.min_det].reset_index(drop=True)
    de = load_pred(a.base, a.splits); de = de[de.det_score >= a.min_det].reset_index(drop=True)
    ks = []
    for d, tag in ((dt, "train"), (de, "eval")):
        keep, Y = select(d, a.merge_px, a.max_nodes); s = np.flatnonzero(keep == np.arange(len(d)))
        k = d.iloc[s][["node_id", "image_filename", "split", "x", "y"]].copy(); k["fold"] = pd.to_numeric(d.fold, errors="coerce").fillna(-1).astype(int).to_numpy()[s] if "fold" in d else -1
        k["Y"] = Y[s]; ks.append(k)
        print(f"{tag}: {len(d)} detection -> {len(s)} nút, {d.image_filename.nunique()} ảnh | nút có nhãn {np.mean(Y[s] != BG):.1%} | detection trong nhóm {np.mean(keep >= 0):.1%}", flush=True)
        if tag == "eval":
            m = keep >= 0
            pd.DataFrame(dict(node_id=d.node_id.to_numpy()[m], keeper=d.node_id.to_numpy()[keep[m]])).to_csv(D / "members.csv", index=False)
    K = pd.concat(ks, ignore_index=True); K.to_csv(D / "keepers.csv", index=False)
    return K


# XUẤT ĐẶC TRƯNG: với mỗi nút lưu vector z của UNI2-h và 7 số hình thái.
@torch.no_grad()
def dump(a, dev):
    from numpy.lib.format import open_memmap
    from features import morph_raw, morph_features
    from t34_e2e_lora import lora_backbone, reset_lora, AMP_DT
    from t62_mslora import MSLoRA, make_views, parse_views, raw_image
    D = root(a); K = pd.read_csv(D / "keepers.csv") if (D / "keepers.csv").exists() else prepare(a)
    tr = np.flatnonzero(K.split.to_numpy() == "train"); ev = np.flatnonzero(K.split.to_numpy() != "train")
    if not (D / "morph.npy").exists():
        nuc = pd.read_csv(WORK / "nuclei.csv"); by = dict(tuple(nuc[nuc.image_filename.isin(set(K.image_filename))].groupby("image_filename")))
        M = None
        for f, idx in tqdm(K.groupby("image_filename", sort=False).indices.items(), desc="đặc trưng nhân"):
            r, h = morph_raw(K[["x", "y"]].to_numpy()[idx], load_mask(f), by.get(f)); v = morph_features(r, h)
            M = np.zeros((len(K), v.shape[1]), np.float32) if M is None else M
            M[idx] = v
        np.save(D / "morph.npy", M)
    fids = list(a.folds or range(N_FOLDS))
    cks = {f: torch.load(WORK / a.save / f"fold{f}.pt", map_location="cpu", weights_only=False) for f in fids}
    c0 = cks[fids[0]]; views = parse_views(c0["views"])
    bb = lora_backbone(c0["backbone"], dev, c0["rank"], ckpt=False)
    model = MSLoRA(bb, len(views), c0["hier"], c0["obj"], c0.get("obj_mlp", False), c0.get("bg", False)).to(dev).eval()
    with torch.autocast(dev.type, dtype=AMP_DT, enabled=dev.type == "cuda"):
        dim = model.encode([torch.zeros(1, 3, inp, inp).to(dev) for _, _, inp in views]).shape[1]
    ztr = D / "z_train.npy"; skip_tr = False
    if getattr(a, "reuse_train", ""):                                       # nút train giống hệt bản <reuse_train> (cùng OOF) -> chép z_train, không mã hoá lại
        Sd = WORK / "t76" / a.reuse_train; Ks = pd.read_csv(Sd / "keepers.csv"); Ks = Ks[Ks.split == "train"]
        same = len(Ks) == len(tr) and (Ks.node_id.to_numpy() == K.node_id.to_numpy()[tr]).all()
        if same and (Sd / "z_train.npy").exists():
            import shutil
            if not ztr.exists():
                shutil.copy(Sd / "z_train.npy", ztr)
            skip_tr = True; print(f"z_train: chép từ {a.reuse_train} ({len(tr)} nút train trùng khớp), chỉ mã hoá nút val / test", flush=True)
        else:
            print(f"!! --reuse_train {a.reuse_train}: nút train KHÔNG khớp -> mã hoá lại đầy đủ", flush=True)
    Ztr = open_memmap(ztr, mode="r+" if ztr.exists() else "w+", dtype=np.float16, shape=(len(tr), dim))
    XY, ftr = K[["x", "y"]].to_numpy(), K.fold.to_numpy()
    pos_tr = pd.Series(np.arange(len(tr)), index=tr)

    def run(idx_all, target, offset, desc):
        for f, sub in tqdm(K.iloc[idx_all].groupby("image_filename", sort=False).indices.items(), desc=desc):
            idx = idx_all[sub]; img = raw_image(f)
            for i in range(0, len(idx), a.eval_bs):
                xs = [x.to(dev) for x in make_views(img, XY[idx[i:i + a.eval_bs]], views)]
                with torch.autocast(dev.type, dtype=AMP_DT, enabled=dev.type == "cuda"):
                    z = model.encode(xs)
                target[offset(idx[i:i + a.eval_bs])] = z.float().cpu().numpy().astype(np.float16)

    for fid in fids:
        mark = D / f"done_f{fid}"
        if mark.exists():
            print(f"fold {fid}: đã dump, bỏ qua", flush=True); continue
        reset_lora(bb, cks[fid]["lora"]); model.load_state_dict(cks[fid]["heads"], strict=False)
        Zev = open_memmap(D / f"z_eval_f{fid}.npy", mode="w+", dtype=np.float16, shape=(len(ev), dim))
        own = tr[ftr[tr] == fid]; print(f"=== dump fold {fid}: {len(own)} nút train (OOF), {len(ev)} nút val / test", flush=True)
        if not skip_tr:
            run(own, Ztr, lambda x: pos_tr[x].to_numpy(), f"fold {fid} train")
        pos_ev = pd.Series(np.arange(len(ev)), index=ev)
        run(ev, Zev, lambda x: pos_ev[x].to_numpy(), f"fold {fid} val/test")
        Zev.flush(); Ztr.flush(); mark.touch()
    print(f"-> {D}", flush=True)


# Đổi xác suất sang logit.
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


# Đọc file dự đoán.
def load_pred(name, splits):
    d = pd.read_csv(WORK / "stage4" / f"pred_{name}.csv")
    return d[d.split.isin(splits) & ~d.source_gt.astype(bool)].reset_index(drop=True)


# Đổi xác suất thành bảng để ghi file nộp.
def to_pred_frame(d, Pj):
    """Xác suất chung 9 lớp -> (base frame cho make_rows, P(c | tb))."""
    O = Pj[:, :N_CLS].sum(1)
    b = d[["image_filename", "x", "y", "det_score"]].copy(); b["plab"] = O
    return b, Pj[:, :N_CLS] / np.clip(O[:, None], 1e-8, None)


# Tính mAP trên một tập ảnh.
def fold_map(d, Pj, gts, a):
    b, P = to_pred_frame(d, Pj)
    return official_map(make_rows(b, P, 8, a.alpha, 100.0, 1.0, 8.0), gts)["map"]


# Ngữ cảnh theo vành khoảng cách quanh nút.
def ring_hist(xy, logp):
    """Ngữ cảnh RÕ NGHĨA, ít chiều (--rings): với mỗi vành khoảng cách, trung bình xác suất v5 8 lớp của các nút trong vành + log số nút. Không dùng nhãn thật. Ra (N, 9 x số vành)."""
    P = softmax(logp)[:, :N_CLS]; d = np.linalg.norm(xy[:, None] - xy[None], axis=2); np.fill_diagonal(d, np.inf); out = []
    for lo, hi in RINGS:
        m = ((d > lo) & (d <= hi)).astype(np.float32); c = m.sum(1, keepdims=True); out += [(m @ P) / np.maximum(c, 1), np.log1p(c) / 4]
    return np.concatenate(out, 1).astype(np.float32)


# Nén đặc trưng z xuống ít chiều (PCA), lưu lại để dùng khi dự đoán.
def fit_pca(Z, n, path):
    """PCA không nhãn trên nút train (lấy mẫu 40k), lưu mean + components để predict dùng lại."""
    from sklearn.decomposition import PCA
    idx = np.sort(np.random.default_rng(SEED).choice(len(Z), min(40000, len(Z)), replace=False)); p = PCA(n, svd_solver="randomized", random_state=SEED).fit(np.asarray(Z[idx]).astype(np.float32))
    np.savez(path, mean=p.mean_, comps=p.components_); print(f"PCA {n} chiều, giữ {p.explained_variance_ratio_.sum():.1%} phương sai", flush=True)


# Áp dụng PCA đã lưu.
def apply_pca(Z, path, bs=20000):
    pc = np.load(path); mu, W = pc["mean"], pc["comps"]
    return np.concatenate([(np.asarray(Z[i:i + bs]).astype(np.float32) - mu) @ W.T for i in range(0, len(Z), bs)]).astype(np.float32)


# Hai số độ tin cậy: là tế bào và điểm detector.
def conf_of(d):
    return np.stack([logit(d.plab.to_numpy(np.float32)), logit(d.det_score.to_numpy(np.float32))], 1).astype(np.float32)


# Lấy dự đoán đúng theo thứ tự của bảng nút.
def aligned(name, K, splits):
    d = load_pred(name, splits).set_index("node_id")
    return d.loc[K.node_id.to_numpy()].reset_index()


# Softmax.
def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


# Ngữ cảnh: nhân to gấp mấy lần nhân trung vị của ảnh, xung quanh đông hay thưa.
def ctx_feats(K, M, raw=None, ctx="cellpose"):
    """Loại A (crop không thấy): log diện tích nhân − log trung vị nhân cả ảnh, log trung vị ảnh, số nhân trong 50 / 100 px, số nút trong 100 px. NaN nếu không có nhân.
    raw (v7, t102): npz mask SAM theo prompt -> log diện tích lấy từ đó. ctx = 'prompt': 'nhân của ảnh' = mask SAM của các NÚT (không dùng CellposeSAM chút nào)."""
    if raw is None:
        st = json.loads((WORK / "morph_stats.json").read_text()); la = M[:, 0] * st["std"][0] + st["mean"][0]; la[M[:, 6] <= 0] = np.nan
    else:
        la = raw["raw"][:, 0].astype(np.float64).copy(); la[~raw["has"]] = np.nan
    if ctx == "prompt":
        h = ~np.isnan(la); nuc = pd.DataFrame(dict(image_filename=K.image_filename[h].to_numpy(), cx=K.x[h].to_numpy(), cy=K.y[h].to_numpy(), area=np.exp(la[h])))
    else:
        nuc = pd.read_csv(WORK / "nuclei.csv", usecols=["image_filename", "cx", "cy", "area"]); nuc = nuc[nuc.image_filename.isin(set(K.image_filename))]
    by = dict(tuple(nuc.groupby("image_filename"))); XY = K[["x", "y"]].to_numpy(float); out = np.full((len(K), 5), np.nan, np.float32)
    for f, idx in K.groupby("image_filename", sort=False).indices.items():
        xy = XY[idx]; out[idx, 4] = [len(v) - 1 for v in cKDTree(xy).query_ball_point(xy, 100)]
        t = by.get(f)
        if t is None or len(t) == 0:
            continue
        med = float(np.log(t.area.median())); tr = cKDTree(t[["cx", "cy"]].to_numpy())
        out[idx, 0] = la[idx] - med; out[idx, 1] = med; out[idx, 2] = [len(v) for v in tr.query_ball_point(xy, 50)]; out[idx, 3] = [len(v) for v in tr.query_ball_point(xy, 100)]
    return out


# SO VỚI CẢ ẢNH: trừ đi mức trung bình của ảnh, để thấy nhân này khác thường thế nào.
def image_rel(K, B, Zp):
    """Chuẩn hoá THEO ẢNH (crop không thấy thang đo của ảnh). R = [z − trung bình z của ảnh, log p v5 − trung bình của ảnh]; I = thành phần lớp của cả ảnh (trung bình p(c | tb) v5) + log số nút.
    Trung bình có trọng số p_tế_bào của v5 để nút nền ít ảnh hưởng. Không dùng nhãn."""
    P = softmax(B); w = np.clip(P[:, :BG].sum(1), 1e-3, None); Pc = P[:, :BG] / w[:, None]; L = np.clip(B, -12, 0)
    R = np.zeros((len(K), Zp.shape[1] + B.shape[1]), np.float32); I = np.zeros((len(K), BG + 1), np.float32); C = np.full((len(K), BG + 2), np.nan, np.float32)
    iN, iI = CLASSES.index("NILM"), CLASSES.index("INFL"); wni = w * (Pc[:, iN] + Pc[:, iI]); rni = Pc[:, iI] / np.clip(Pc[:, iN] + Pc[:, iI], 1e-6, None)
    for _, idx in K.groupby("image_filename", sort=False).indices.items():
        ww = w[idx] / w[idx].sum(); R[idx, :Zp.shape[1]] = Zp[idx] - ww @ Zp[idx]; R[idx, Zp.shape[1]:] = L[idx] - ww @ L[idx]; I[idx, :BG] = ww @ Pc[idx]; I[idx, BG] = np.log(len(idx))
        # C (v7 #7): ngữ cảnh ảnh KHÔNG TÍNH CHÍNH NÓ (leave-one-out): tỉ lệ INFL/(NILM+INFL) của các tế bào KHÁC, thành phần lớp của các tế bào khác, log tổng trọng số
        Wo = w[idx].sum() - w[idx]; Sn = wni[idx].sum() - wni[idx]
        C[idx, 0] = np.where(Sn > 1e-3, ((wni[idx] * rni[idx]).sum() - wni[idx] * rni[idx]) / np.maximum(Sn, 1e-6), np.nan)
        C[idx, 1:BG + 1] = ((w[idx] @ Pc[idx])[None] - w[idx, None] * Pc[idx]) / np.maximum(Wo, 1e-6)[:, None]; C[idx, BG + 1] = np.log1p(Wo)
    return R, I, C


# Đường dẫn ảnh.
def img_file(name, split):
    return FINAL_IMG_DIR / name if split == "final" else image_path(name)


# Lấy điểm từng lớp của detector quanh mỗi nút.
def q_raw(base, raw):
    Q = np.zeros((len(base), N)); by = dict(tuple(raw.groupby("image_filename")))
    for f, g in base.groupby("image_filename"):
        r = by.get(f)
        if r is None:
            continue
        tree = cKDTree(r[["x", "y"]].to_numpy()); sc = r.score.to_numpy(); cl = r["class"].to_numpy().astype(int)
        for i, nb in zip(g.index, tree.query_ball_point(g[["x", "y"]].to_numpy(), FUSE_PX)):
            for j in nb:
                Q[i, cl[j]] = max(Q[i, cl[j]], sc[j])
    return Q


# Đọc tham số dòng lệnh. Chỉ còn lệnh 'dump'.
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    du = sub.add_parser("dump")
    du.add_argument("--min_det", type=float, default=0.01); du.add_argument("--merge_px", type=float, default=16.0); du.add_argument("--max_nodes", type=int, default=150)
    du.add_argument("--splits", nargs="+", default=["val", "test"]); du.add_argument("--eval_bs", type=int, default=128)
    du.add_argument("--oof", default="MS_bg_oofall"); du.add_argument("--base", default="MS_bg")
    du.add_argument("--reuse_train", default="", help="tên save t76 có CÙNG nút train (vd ms_bgC) -> chép z_train.npy, bỏ mã hoá train")
    du.add_argument("--save", default="ms_bg"); du.add_argument("--folds", type=int, nargs="*", default=[]); du.add_argument("--device", default="cuda"); du.add_argument("--alpha", type=float, default=1.25)
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    dump(a, dev)
