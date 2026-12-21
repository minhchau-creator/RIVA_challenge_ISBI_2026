"""v6.2 · GNN NGỮ CẢNH trên nền v5 (ms_bg). Chỉ dữ liệu RIVA. Câu hỏi: nối các tế bào trong bán kính R có thêm thông tin so với z của UNI2-h + LoRA không?
Nút = detection sau khi gộp 16 px (giữ detection có det^1.25 · p_tế_bào cao nhất, tối đa --max_nodes nút / ảnh).
Đặc trưng nút (--feat): z (UNI2-h + LoRA của v5) ‖ morph (6 đặc trưng mask nhân CellposeSAM + cờ, tuỳ chọn) ‖ logit p_tế_bào, logit det. KHÔNG có nhãn nào trong đầu vào.
Cạnh = --k hàng xóm gần nhất trong bán kính --radius px; đặc trưng cạnh: dx, dy, d, Δ logit det, Δ logit p_tế_bào, cờ hợp lệ.
Ra: logit 9 lớp = logit 9 lớp của v5 + Δ (lớp ra Δ khởi tạo 0 -> lúc đầu đúng bằng v5). Nhãn loss: nút chứa detection đã ghép GT -> lớp GT, còn lại -> NỀN.
--no_graph: cùng kiến trúc nhưng cắt mọi cạnh = MLP trên chính đặc trưng nút -> MỐC để biết riêng phần ĐỒ THỊ đóng góp bao nhiêu.
z ảnh train lấy từ model fold CHƯA thấy ảnh đó (OOF). Val / test: GNN fold g đọc z + logit của RIÊNG model v5 fold g (khớp phân bố lúc train); Δ trung bình 5 GNN cộng vào v5 trung bình 5 fold;
detection bị gộp vào nút nhận cùng Δ của nút đó; detection ngoài --max_nodes giữ nguyên v5.
Cần có sẵn: stage4/pred_<--oof>.csv (t62 --oof --oof_all), pred_<--base>.csv, pred_<--base_fold>.csv từng fold (t62 --predict --folds f), nuclei.csv, morph_stats.json.
Chạy:  python -u src/stage2/t76_gnn_context.py dump    --save ms_bg
       python -u src/stage2/t76_gnn_context.py train   --save ms_bg --tag z_mlp --feat z --no_graph
       python -u src/stage2/t76_gnn_context.py train   --save ms_bg --tag z_gnn --feat z
       python -u src/stage2/t76_gnn_context.py train   --save ms_bg --tag zm_gnn --feat z morph
       python -u src/stage2/t76_gnn_context.py predict --save ms_bg --tag z_gnn --name MS_bg_zgnn
       python src/stage3/t51_submit.py --preds MS_bg_zgnn --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1
Kết quả: <RIVA3_WORK>/t76/<save>/{keepers.csv, members.csv, z_train.npy, z_eval_f*.npy, morph.npy, <tag>/fold*.pt}, <RIVA3_OUT>/t76_gnn/<tag>_history.csv, stage4/pred_<name>.csv
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from tqdm import tqdm

from config import WORK, OUT, N_FOLDS, SEED, CLASSES, ANN_DIR, load_mask
from t74_gnn_dedup import logit, load_pred, to_pred_frame, fold_map

N_CLS = len(CLASSES); BG = N_CLS
RES = OUT / "t76_gnn"
EDIM = 6
RINGS = [(0, 75), (75, 150), (150, 300), (300, 600)]                          # vành khoảng cách (px) cho --rings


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


# Dựng đồ thị hàng xóm (mạng đồ thị là thí nghiệm, bản cuối không dùng).
def build_graphs(K, base, conf, Z, M, feats, k, radius, rings=False):
    """K: bảng nút; base (N, 9) log p v5; conf (N, 2) [logit p_tb, logit det]; Z (N, dim); M (N, m). Mỗi ảnh -> dict tensor."""
    XY = K[["x", "y"]].to_numpy(np.float32); Y = K.Y.to_numpy(np.int64); out = []
    for f, idx in K.groupby("image_filename", sort=False).indices.items():
        n = len(idx); kk = min(k, n - 1); nb = np.full((n, k), -1, np.int64); e = np.zeros((n, k, EDIM), np.float32)
        if kk > 0:
            dist, j = cKDTree(XY[idx]).query(XY[idx], kk + 1); dist, j = dist[:, 1:], j[:, 1:]; ok = dist <= radius
            nb[:, :kk] = np.where(ok, j, -1); src, dst = idx[:, None], idx[j]
            e[:, :kk, :2] = (XY[dst] - XY[src]) / 100.0; e[:, :kk, 2] = dist / 100.0
            e[:, :kk, 3:5] = (conf[dst] - conf[src])[..., ::-1] / 4; e[:, :kk, 5] = 1.0; e[:, :kk] *= ok[..., None]
        parts = [conf[idx] / 4]
        if "z" in feats:
            parts.insert(0, Z[idx].astype(np.float32))
        if "morph" in feats:
            parts.insert(0, M[idx])
        if rings:
            parts += [np.clip(base[idx], -12, 0) / 6, ring_hist(XY[idx], base[idx])]
        out.append(dict(name=f, pos=idx, x=torch.from_numpy(np.concatenate(parts, 1).astype(np.float32)), base=torch.from_numpy(base[idx]), y=torch.from_numpy(Y[idx]),
                        nb=torch.from_numpy(nb), e=torch.from_numpy(e)))
    return out


# Lớp attention trên cạnh đồ thị.
class EdgeAttn(nn.Module):
    def __init__(self, d, heads=4, drop=0.1):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.q = nn.Linear(d, d); self.kv = nn.Linear(d + EDIM, 2 * d); self.eb = nn.Linear(EDIM, heads)
        self.o = nn.Linear(d, d); self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d)); self.drop = nn.Dropout(drop)

    def forward(self, h, nb, e):
        N, K = nb.shape; z = self.n1(h); hj = z[nb.clamp(min=0)]
        k, v = self.kv(torch.cat([hj, e], -1)).chunk(2, -1)
        q = self.q(z).view(N, 1, self.h, self.dk)
        k, v = k.view(N, K, self.h, self.dk), v.view(N, K, self.h, self.dk)
        a = ((q * k).sum(-1) / self.dk ** 0.5 + self.eb(e)).masked_fill((nb < 0)[..., None], -1e4)
        w = torch.softmax(a, 1) * (nb >= 0)[..., None]
        h = h + self.drop(self.o((w[..., None] * v).sum(1).reshape(N, -1)))
        return h + self.drop(self.ff(self.n2(h)))


# Mạng đồ thị ngữ cảnh (bản cuối không dùng).
class CtxGNN(nn.Module):
    def __init__(self, dim_in, d=192, layers=3, drop=0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(dim_in), nn.Linear(dim_in, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d))
        self.blocks = nn.ModuleList([EdgeAttn(d, drop=drop) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, N_CLS + 1))
        nn.init.zeros_(self.out[1].weight); nn.init.zeros_(self.out[1].bias)

    def forward(self, g, dev, no_graph=False, drop_ctx=0.0):
        h = self.inp(g["x"].to(dev)); nb, e = g["nb"].to(dev), g["e"].to(dev)
        if no_graph:
            nb = torch.full_like(nb, -1)
        elif self.training and drop_ctx:                                       # tắt ngữ cảnh ngẫu nhiên từng nút: chống học thuộc 'kiểu slide'
            nb = torch.where((torch.rand(nb.shape[0], device=dev) < drop_ctx)[:, None], torch.full_like(nb, -1), nb)
        for b in self.blocks:
            h = b(h, nb, e)
        return self.out(h)


# Hai số độ tin cậy: là tế bào và điểm detector.
def conf_of(d):
    return np.stack([logit(d.plab.to_numpy(np.float32)), logit(d.det_score.to_numpy(np.float32))], 1).astype(np.float32)


# Lấy dự đoán đúng theo thứ tự của bảng nút.
def aligned(name, K, splits):
    d = load_pred(name, splits).set_index("node_id")
    return d.loc[K.node_id.to_numpy()].reset_index()


# Chạy mạng đồ thị.
@torch.no_grad()
def infer_delta(model, graphs, n, dev, no_graph):
    model.eval(); D = np.zeros((n, N_CLS + 1), np.float32)
    for g in graphs:
        D[g["pos"]] = model(g, dev, no_graph).float().cpu().numpy()
    model.train()
    return D


# Softmax.
def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


# Train mạng đồ thị.
def train(a, dev):
    D = root(a); K = pd.read_csv(D / "keepers.csv"); Kt = K[K.split == "train"].reset_index(drop=True)
    M = np.load(D / "morph.npy", mmap_mode="r")[:len(Kt)] if "morph" in a.feat else None
    Z = np.load(D / "z_train.npy", mmap_mode="r") if "z" in a.feat else None
    if a.limit_images:
        keep = set(sorted(Kt.image_filename.unique())[:a.limit_images]); s = Kt.image_filename.isin(keep).to_numpy()
        Kt = Kt[s].reset_index(drop=True); Z = None if Z is None else Z[s]; M = None if M is None else M[s]
    (D / a.tag).mkdir(parents=True, exist_ok=True)
    if Z is not None and a.pca:
        fit_pca(Z, a.pca, D / a.tag / "pca.npz"); Z = apply_pca(Z, D / a.tag / "pca.npz")
    d = aligned(a.oof, Kt, ["train"]); B = joint_logp(d); C = conf_of(d)
    t0 = time.time(); graphs = build_graphs(Kt, B, C, Z, M, a.feat, a.k, a.radius, a.rings)
    fold_img = Kt.groupby("image_filename").fold.first()
    ann = pd.read_csv(ANN_DIR / "train.csv")[["image_filename", "x", "y", "width", "height", "class"]]
    cnt = np.bincount(Kt.Y, minlength=N_CLS + 1).astype(float); print(f"{len(Kt)} nút, {len(graphs)} ảnh ({time.time() - t0:.0f}s) | nền {cnt[BG] / cnt.sum():.1%} | --feat {a.feat} | no_graph {a.no_graph} | rings {a.rings} | pca {a.pca} | d {a.d} | drop {a.drop} | wd {a.wd} | {graphs[0]['x'].shape[1]} chiều vào", flush=True)
    cw = torch.as_tensor((cnt.sum() / np.maximum(cnt, 1)) ** a.cw_pow, dtype=torch.float32, device=dev); cw = cw / cw.mean()
    RES.mkdir(parents=True, exist_ok=True)
    dim_in = graphs[0]["x"].shape[1]; hist = []
    for f in (a.folds or range(N_FOLDS)):
        torch.manual_seed(SEED + f); rng = np.random.default_rng(SEED + f)
        tr = [g for g in graphs if fold_img[g["name"]] != f]; ho = [g for g in graphs if fold_img[g["name"]] == f]
        if not tr or not ho:
            continue
        hp = np.concatenate([g["pos"] for g in ho]); dh = d.iloc[hp].reset_index(drop=True)
        gts = ann[ann.image_filename.isin({g["name"] for g in ho})]
        base_map = fold_map(dh, softmax(B[hp]), gts, a)
        print(f"\n== fold {f}: {len(tr)} ảnh train, {len(ho)} ảnh giữ lại | mAP v5 (trên cùng tập nút): {base_map:.4f}", flush=True)
        model = CtxGNN(dim_in, a.d, a.layers, a.drop).to(dev); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        meta = dict(d=a.d, layers=a.layers, k=a.k, radius=a.radius, feat=a.feat, no_graph=a.no_graph, dim_in=dim_in, rings=a.rings, pca=a.pca, drop=a.drop)
        torch.save(dict(state=model.state_dict(), step=0, map=base_map, **meta), D / a.tag / f"fold{f}.pt")
        best, step, t0 = base_map, 0, time.time()
        for ep in range(a.epochs):
            for i in rng.permutation(len(tr)):
                g = tr[i]; out = g["base"].to(dev) + model(g, dev, a.no_graph, a.drop_ctx)
                loss = F.cross_entropy(out, g["y"].to(dev), weight=cw) / a.accum; loss.backward(); step += 1
                if step % a.accum == 0:
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
            Dl = infer_delta(model, ho, len(Kt), dev, a.no_graph)
            m = fold_map(dh, softmax(B[hp] + Dl[hp]), gts, a)
            hist.append(dict(fold=f, epoch=ep + 1, loss=float(loss) * a.accum, map_holdout=m, map_v5=base_map))
            star = ""
            if m > best:
                best, star = m, " *"
                torch.save(dict(state=model.state_dict(), step=ep + 1, map=m, **meta), D / a.tag / f"fold{f}.pt")
            print(f"   epoch {ep + 1}/{a.epochs} loss {float(loss) * a.accum:.3f} | mAP giữ lại {m:.4f} ({m - base_map:+.4f}) ({time.time() - t0:.0f}s){star}", flush=True)
        print(f"-> fold {f}: v5 {base_map:.4f} -> tốt nhất {best:.4f} ({best - base_map:+.4f})", flush=True)
        pd.DataFrame(hist).to_csv(RES / f"{a.tag}_history.csv", index=False, float_format="%.4f")
    h = pd.DataFrame(hist)
    if len(h):
        b = h.loc[h.groupby("fold").map_holdout.idxmax()]; bb = np.maximum(b.map_holdout, b.map_v5)
        print(f"\n== {a.tag}: trung bình {len(b)} fold | mAP giữ lại v5 {b.map_v5.mean():.4f} -> {bb.mean():.4f} ({(bb - b.map_v5).mean():+.4f})", flush=True)
        e = h.assign(gain=h.map_holdout - h.map_v5).groupby("epoch").gain.mean(); print(f"== {a.tag}: lợi trung bình theo EPOCH CỐ ĐỊNH (không chọn theo fold): " + " ".join(f"{k}:{v:+.4f}" for k, v in e.items()), flush=True)


# Dự đoán bằng mạng đồ thị.
def predict(a, dev):
    D = root(a); K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum()); Ke = K.iloc[nt:].reset_index(drop=True); splits = sorted(Ke.split.unique())
    M = np.load(D / "morph.npy", mmap_mode="r")[nt:]
    Dl, n = np.zeros((len(Ke), N_CLS + 1), np.float32), 0
    for f in (a.folds or range(N_FOLDS)):
        ck = torch.load(D / a.tag / f"fold{f}.pt", map_location="cpu", weights_only=False)
        model = CtxGNN(ck["dim_in"], ck["d"], ck["layers"], ck.get("drop", 0.1)).to(dev); model.load_state_dict(ck["state"])
        df = aligned(a.base_fold.format(f=f), Ke, splits); Ze = np.load(D / f"z_eval_f{f}.npy", mmap_mode="r")
        if ck.get("pca") and "z" in ck["feat"]:
            Ze = apply_pca(Ze, D / a.tag / "pca.npz")
        g = build_graphs(Ke, joint_logp(df), conf_of(df), Ze, M, ck["feat"], ck["k"], ck["radius"], ck.get("rings", False))
        Dl += infer_delta(model, g, len(Ke), dev, ck["no_graph"]); n += 1
        print(f"   fold {f}: epoch {ck['step']} (mAP giữ lại {ck['map']:.4f})", flush=True)
    Dl /= n
    full = pd.read_csv(WORK / "stage4" / f"pred_{a.base}.csv"); dl_by = pd.Series(np.arange(len(Ke)), index=Ke.node_id.to_numpy())
    mem = pd.read_csv(D / "members.csv"); pos_full = pd.Series(np.arange(len(full)), index=full.node_id.to_numpy())
    ri = pos_full[mem.node_id.to_numpy()].to_numpy(); sub = full.iloc[ri]
    Pj = softmax(joint_logp(sub) + Dl[dl_by[mem.keeper.to_numpy()].to_numpy()])
    O = Pj[:, :N_CLS].sum(1); P = Pj[:, :N_CLS] / np.clip(O[:, None], 1e-8, None)
    cols = [f"logit_{c}" for c in range(N_CLS)]; L = full[cols].to_numpy().copy(); L[ri] = np.log(P + 1e-8); full[cols] = L
    pl = full.plab.to_numpy().copy(); pl[ri] = O; full["plab"] = pl
    dst = WORK / "stage4" / f"pred_{a.name}.csv"; full.to_csv(dst, index=False, float_format="%.5f")
    print(f"{len(ri)} detection được cập nhật, |Δ| trung bình {np.abs(Dl).mean():.3f} -> {dst}", flush=True)


# Chấm trên val.
def evalval(a, dev):
    """Chấm val RIVA ĐÚNG NHƯ fold giữ lại: chỉ trên nút (không bản trùng), không τ. (1) từng fold: logit v5 fold f + Δ GNN fold f; (2) logit v5 trung bình 5 fold + Δ trung bình (cách predict đang ghép)."""
    D = root(a); K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum()); Ke = K.iloc[nt:].reset_index(drop=True); m = (Ke.split == "val").to_numpy(); Kv = Ke[m].reset_index(drop=True)
    gts = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]; Mv = np.asarray(np.load(D / "morph.npy", mmap_mode="r")[nt:][m]); Dsum, n, r0, r1 = np.zeros((len(Kv), N_CLS + 1), np.float32), 0, [], []
    for f in (a.folds or range(N_FOLDS)):
        ck = torch.load(D / a.tag / f"fold{f}.pt", map_location="cpu", weights_only=False); model = CtxGNN(ck["dim_in"], ck["d"], ck["layers"], ck.get("drop", 0.1)).to(dev); model.load_state_dict(ck["state"])
        df = aligned(a.base_fold.format(f=f), Kv, ["val"]); Ze = np.asarray(np.load(D / f"z_eval_f{f}.npy", mmap_mode="r")[m])
        if ck.get("pca") and "z" in ck["feat"]:
            Ze = apply_pca(Ze, D / a.tag / "pca.npz")
        B = joint_logp(df); g = build_graphs(Kv, B, conf_of(df), Ze, Mv, ck["feat"], ck["k"], ck["radius"], ck.get("rings", False)); Dl = infer_delta(model, g, len(Kv), dev, ck["no_graph"]); Dsum += Dl; n += 1
        x0, x1 = fold_map(df, softmax(B), gts, a), fold_map(df, softmax(B + Dl), gts, a); r0.append(x0); r1.append(x1); print(f"   fold {f}: v5 {x0:.4f} -> GNN {x1:.4f} ({x1 - x0:+.4f})", flush=True)
    d = aligned(a.base, Kv, ["val"]); B = joint_logp(d); x0, x1 = fold_map(d, softmax(B), gts, a), fold_map(d, softmax(B + Dsum / n), gts, a)
    print(f"== {a.tag} val, chỉ nút, không τ | từng fold: v5 {np.mean(r0):.4f} -> GNN {np.mean(r1):.4f} ({np.mean(r1) - np.mean(r0):+.4f}), số fold dương {int((np.array(r1) > np.array(r0)).sum())}/{n} | trung bình 5 fold: v5 {x0:.4f} -> GNN {x1:.4f} ({x1 - x0:+.4f})", flush=True)


# Thử nghiệm train và chấm ngay trên val.
def cvval(a, dev):
    """THỬ NGHIỆM SẠCH: train và chấm ngay trên VAL, chia 5 phần theo slide. Trên val, cả detector lẫn model phân loại đều chưa thấy ảnh -> không có lệch 'detector đã thấy ảnh train'.
    Đầu vào: log p v5 của chính nút + (tuỳ --mask_rings) xác suất láng giềng theo vành. --mask_rings = mốc chỉ hiệu chỉnh logit, không có ngữ cảnh. Chấm chỉ trên nút, không τ, epoch cố định. CHỈ để chẩn đoán, không dùng cho file nộp."""
    from sklearn.model_selection import GroupKFold
    from config import slide_of
    D = root(a); K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum()); Ke = K.iloc[nt:].reset_index(drop=True); Kv = Ke[Ke.split == "val"].reset_index(drop=True)
    gts_all = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]; d = aligned(a.base, Kv, ["val"]); B = joint_logp(d)
    graphs = build_graphs(Kv, B, conf_of(d), None, None, ["none"], a.k, a.radius, True); nr = 9 * len(RINGS)
    if a.mask_rings:
        for g in graphs:
            g["x"][:, -nr:] = 0
    names = np.array([g["name"] for g in graphs]); slides = np.array([slide_of(n) for n in names]); print(f"val: {len(graphs)} ảnh, {len(set(slides))} slide, {len(Kv)} nút | mask_rings {a.mask_rings} | epochs {a.epochs} | chấm mỗi {a.eval_every} epoch", flush=True); hist = []
    for f, (tr_i, ho_i) in enumerate(GroupKFold(5).split(names, groups=slides)):
        torch.manual_seed(SEED + f); rng = np.random.default_rng(SEED + f); tr, ho = [graphs[i] for i in tr_i], [graphs[i] for i in ho_i]; hp = np.concatenate([g["pos"] for g in ho]); dh = d.iloc[hp].reset_index(drop=True); gts = gts_all[gts_all.image_filename.isin(set(names[ho_i]))]
        cnt = np.bincount(np.concatenate([g["y"].numpy() for g in tr]), minlength=N_CLS + 1).astype(float); cw = torch.as_tensor((cnt.sum() / np.maximum(cnt, 1)) ** a.cw_pow, dtype=torch.float32, device=dev); cw = cw / cw.mean()
        base = fold_map(dh, softmax(B[hp]), gts, a); model = CtxGNN(graphs[0]["x"].shape[1], a.d, a.layers, a.drop).to(dev); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd); step = 0
        for ep in range(a.epochs):
            for i in rng.permutation(len(tr)):
                g = tr[i]; loss = F.cross_entropy(g["base"].to(dev) + model(g, dev, True, 0.0), g["y"].to(dev), weight=cw) / a.accum; loss.backward(); step += 1
                if step % a.accum == 0:
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
            if (ep + 1) % a.eval_every == 0:
                Dl = infer_delta(model, ho, len(Kv), dev, True); m = fold_map(dh, softmax(B[hp] + Dl[hp]), gts, a); hist.append(dict(fold=f, epoch=ep + 1, gain=m - base, base=base)); print(f"   phần {f} ({len(ho)} ảnh) epoch {ep + 1}: v5 {base:.4f} -> {m:.4f} ({m - base:+.4f})", flush=True)
    h = pd.DataFrame(hist); e = h.groupby("epoch").gain.mean(); n = h.groupby("epoch").gain.apply(lambda x: int((x > 0).sum())); print(f"== cvval mask_rings={a.mask_rings}: lợi trung bình theo epoch cố định: " + " ".join(f"{k}:{v:+.4f}({n[k]}/5)" for k, v in e.items()), flush=True)


# Đọc tham số dòng lệnh.
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    du, t, p, ev, cv = sub.add_parser("dump"), sub.add_parser("train"), sub.add_parser("predict"), sub.add_parser("evalval"), sub.add_parser("cvval")
    cv.add_argument("--base", default="MS_bg"); cv.add_argument("--mask_rings", action="store_true"); cv.add_argument("--k", type=int, default=30); cv.add_argument("--radius", type=float, default=150.0); cv.add_argument("--d", type=int, default=64); cv.add_argument("--layers", type=int, default=2); cv.add_argument("--drop", type=float, default=0.3); cv.add_argument("--wd", type=float, default=0.01); cv.add_argument("--lr", type=float, default=1e-4); cv.add_argument("--epochs", type=int, default=60); cv.add_argument("--accum", type=int, default=4); cv.add_argument("--eval_every", type=int, default=10); cv.add_argument("--cw_pow", type=float, default=0.5)
    ev.add_argument("--base", default="MS_bg"); ev.add_argument("--base_fold", default="MS_bg_f{f}"); ev.add_argument("--tag", required=True)
    du.add_argument("--min_det", type=float, default=0.01); du.add_argument("--merge_px", type=float, default=16.0); du.add_argument("--max_nodes", type=int, default=150)
    du.add_argument("--splits", nargs="+", default=["val", "test"]); du.add_argument("--eval_bs", type=int, default=128)
    du.add_argument("--oof", default="MS_bg_oofall"); du.add_argument("--base", default="MS_bg")
    du.add_argument("--reuse_train", default="", help="tên save t76 có CÙNG nút train (vd ms_bgC) -> chép z_train.npy, bỏ mã hoá train")
    t.add_argument("--oof", default="MS_bg_oofall"); t.add_argument("--tag", required=True); t.add_argument("--feat", nargs="+", default=["z"], choices=["z", "morph", "none"])
    t.add_argument("--no_graph", action="store_true", help="cắt mọi cạnh: MLP trên đặc trưng nút (mốc so sánh)")
    t.add_argument("--k", type=int, default=30); t.add_argument("--radius", type=float, default=150.0); t.add_argument("--d", type=int, default=192); t.add_argument("--layers", type=int, default=3)
    t.add_argument("--epochs", type=int, default=20); t.add_argument("--accum", type=int, default=8); t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--rings", action="store_true", help="thêm ngữ cảnh ít chiều: xác suất v5 của láng giềng theo 4 vành 0–75–150–300–600 px + log p v5 của chính nút")
    t.add_argument("--pca", type=int, default=0, help="giảm z còn n chiều (PCA không nhãn), 0 = giữ nguyên"); t.add_argument("--drop", type=float, default=0.1); t.add_argument("--wd", type=float, default=1e-3)
    t.add_argument("--cw_pow", type=float, default=0.5); t.add_argument("--drop_ctx", type=float, default=0.3); t.add_argument("--limit_images", type=int, default=0)
    p.add_argument("--base", default="MS_bg"); p.add_argument("--base_fold", default="MS_bg_f{f}"); p.add_argument("--tag", required=True); p.add_argument("--name", required=True)
    for x in (du, t, p, ev, cv):
        x.add_argument("--save", default="ms_bg"); x.add_argument("--folds", type=int, nargs="*", default=[]); x.add_argument("--device", default="cuda"); x.add_argument("--alpha", type=float, default=1.25)
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    {"dump": dump, "train": train, "predict": predict, "evalval": evalval, "cvval": cvval}[a.cmd](a, dev)
