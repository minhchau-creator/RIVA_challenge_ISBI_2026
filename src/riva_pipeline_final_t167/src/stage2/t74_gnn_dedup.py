"""v6 · GNN CHẤM LẠI ĐIỂM + GỘP TRÙNG có NHÃN NỀN, đặt sau v5 (ms_bg). Chỉ dữ liệu RIVA.
Vấn đề: trên val có ~34 000 detection rác (> 33 px khỏi GT) và ~29 000 BẢN TRÙNG (<= 33 px, không được ghép) so với 2 557 tế bào thật;
p_tế_bào của v5 tách thật / trùng chỉ AUC 0.56 (một detection không biết hàng xóm của nó đang "giành" cùng tế bào).
Graph Transformer của v3 BỎ QUA nút không nhãn khi tính loss; ở đây mọi nút đều có nhãn 9 lớp:
  detection được ghép GT (Hungarian <= 15 px, t18) -> lớp GT ; mọi detection khác (rác + bản trùng) -> NỀN.
Đồ thị mỗi ảnh: nút = mọi detection (det_score >= --min_det); cạnh = --k hàng xóm gần nhất (mặc định 30) trong bán kính --radius px.
  Đặc trưng nút: log p_v5(lớp | tế bào) (8), logit p_tế_bào, logit det_score.   Đặc trưng cạnh: dx/100, dy/100, d/100, Δ logit det, Δ logit p_tế_bào,
  cùng argmax lớp hay không, độ tương đồng xác suất lớp (tích vô hướng).
  Mỗi lớp: attention trên k hàng xóm (khoá / giá trị = [h_j ‖ e_ij], bias theo cạnh), residual + FFN; --layers lớp.
  Ra: logit 9 lớp = logit 9 lớp của v5 [log p_chung(c) = log p(c|tb) + log p_tb ; nền = log(1 - p_tb)] + Δ, lớp ra Δ khởi tạo 0 -> lúc đầu = v5.
Loss: CE 9 lớp (trọng số lớp (1 / tần suất)^--cw_pow), mỗi bước 1 ảnh, cộng dồn --accum ảnh.
Dữ liệu train: dự đoán OOF của v5 cho MỌI detection ảnh train (t62 --predict --oof --oof_all), 5 fold theo slide như v5;
  chọn bước theo mAP CHÍNH THỨC (riva_metrics) trên fold giữ lại (top-8, α 1.25, box 100, dedup 8, không gộp 16 px) -> in kèm mAP của v5 trên cùng fold.
predict: val / test dùng v5 trung bình 5 fold (pred_<--base>), trung bình 5 GNN -> stage4/pred_<--name>.csv (logit = log p(lớp | tế bào), plab = 1 - p_nền).
  LƯU Ý: đặc trưng train là OOF 1 model, đặc trưng val / test là trung bình 5 model (mượt hơn) -> lệch nhẹ phân bố.
Chạy:  python -u src/stage2/t62_mslora.py --save ms_bg --predict --oof --oof_all --pred_name MS_bg_oofall --splits train
       python -u src/stage2/t74_gnn_dedup.py train   --oof MS_bg_oofall --tag g1
       python -u src/stage2/t74_gnn_dedup.py predict --base MS_bg --tag g1 --name MS_bg_gnn
       python src/stage3/t51_submit.py --preds MS_bg_gnn --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 0 16 --gamma 1 --la_tau 0 1
Kết quả: <RIVA3_WORK>/t74/<tag>/fold{f}.pt, <RIVA3_OUT>/t74_gnn/<tag>_history.csv, <RIVA3_WORK>/stage4/pred_<name>.csv
"""
# THƯ VIỆN (mạng đồ thị gộp trùng là bản cũ; bản cuối chỉ mượn hàm đọc dự đoán và tính mAP)
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree

from config import WORK, OUT, N_FOLDS, SEED, CLASSES, ANN_DIR
from t51_submit import official_map, make_rows

N_CLS = len(CLASSES); BG = N_CLS
D_DIR, RES = WORK / "t74", OUT / "t74_gnn"
EDIM = 8


# Đổi xác suất sang logit.
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


# Đọc file dự đoán.
def load_pred(name, splits):
    d = pd.read_csv(WORK / "stage4" / f"pred_{name}.csv")
    return d[d.split.isin(splits) & ~d.source_gt.astype(bool)].reset_index(drop=True)


# Dựng đồ thị hàng xóm của mỗi ảnh.
def build_graphs(d, k, radius):
    """Mỗi ảnh -> dict tensor: x (N, 10), base (N, 9), y (N,), nb (N, k) chỉ số hàng xóm (-1 = không có), e (N, k, EDIM), idx (vị trí trong d)."""
    L = d[[f"logit_{c}" for c in range(N_CLS)]].to_numpy(np.float32)
    L = L - np.log(np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True)) - L.max(1, keepdims=True)   # log p(c | tb)
    pt = np.clip(d.plab.to_numpy(np.float32), 1e-6, 1 - 1e-6); det = np.clip(d.det_score.to_numpy(np.float32), 1e-6, 1 - 1e-6)
    lpt, ldet = logit(pt).astype(np.float32), logit(det).astype(np.float32)
    base = np.concatenate([L + np.log(pt)[:, None], np.log1p(-pt)[:, None]], 1).astype(np.float32)
    X = np.concatenate([L, lpt[:, None] / 4, ldet[:, None] / 4], 1).astype(np.float32)
    y = np.where(d.y_label.to_numpy() >= 0, d.y_label.to_numpy(), BG).astype(np.int64)
    P = np.exp(L); am = L.argmax(1)
    XY = d[["x", "y"]].to_numpy(np.float32)
    graphs = []
    for f, idx in d.groupby("image_filename", sort=False).indices.items():
        n = len(idx); kk = min(k, n - 1)
        nb = np.full((n, k), -1, np.int64); e = np.zeros((n, k, EDIM), np.float32)
        if kk > 0:
            dist, j = cKDTree(XY[idx]).query(XY[idx], kk + 1)
            dist, j = dist[:, 1:], j[:, 1:]
            ok = dist <= radius
            nb[:, :kk] = np.where(ok, j, -1)
            src = idx[:, None]; dst = idx[j]
            dxy = (XY[dst] - XY[src]) / 100.0
            e[:, :kk, 0:2] = dxy; e[:, :kk, 2] = dist / 100.0
            e[:, :kk, 3] = (ldet[dst] - ldet[src]) / 4; e[:, :kk, 4] = (lpt[dst] - lpt[src]) / 4
            e[:, :kk, 5] = (am[dst] == am[src]); e[:, :kk, 6] = (P[dst] * P[src]).sum(-1)
            e[:, :kk, 7] = 1.0
            e[:, :kk] *= ok[..., None]
        graphs.append(dict(name=f, idx=idx, x=torch.from_numpy(X[idx]), base=torch.from_numpy(base[idx]), y=torch.from_numpy(y[idx]),
                           nb=torch.from_numpy(nb), e=torch.from_numpy(e)))
    return graphs


# Lớp attention trên cạnh.
class EdgeAttn(nn.Module):
    def __init__(self, d, heads=4, drop=0.1):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.q = nn.Linear(d, d); self.kv = nn.Linear(d + EDIM, 2 * d); self.eb = nn.Linear(EDIM, heads)
        self.o = nn.Linear(d, d); self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d)); self.drop = nn.Dropout(drop)

    def forward(self, h, nb, e):
        N, K = nb.shape
        z = self.n1(h)
        hj = z[nb.clamp(min=0)]                                                       # (N, K, d)
        k, v = self.kv(torch.cat([hj, e], -1)).chunk(2, -1)
        q = self.q(z).view(N, 1, self.h, self.dk)
        k, v = k.view(N, K, self.h, self.dk), v.view(N, K, self.h, self.dk)
        a = (q * k).sum(-1) / self.dk ** 0.5 + self.eb(e)                              # (N, K, h)
        a = a.masked_fill((nb < 0)[..., None], -1e4)
        w = torch.softmax(a, 1) * (nb >= 0)[..., None]
        m = (w[..., None] * v).sum(1).reshape(N, -1)
        h = h + self.drop(self.o(m))
        return h + self.drop(self.ff(self.n2(h)))


# Mạng chấm lại và gộp trùng.
class DedupGNN(nn.Module):
    def __init__(self, d=96, layers=3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(N_CLS + 2, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([EdgeAttn(d) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, N_CLS + 1))
        nn.init.zeros_(self.out[1].weight); nn.init.zeros_(self.out[1].bias)

    def forward(self, g, dev):
        h = self.inp(g["x"].to(dev)); nb, e = g["nb"].to(dev), g["e"].to(dev)
        for b in self.blocks:
            h = b(h, nb, e)
        return g["base"].to(dev) + self.out(h)


# Chạy mạng.
@torch.no_grad()
def infer(model, graphs, n, dev):
    model.eval(); out = np.zeros((n, N_CLS + 1), np.float32)
    for g in graphs:
        out[g["idx"]] = torch.softmax(model(g, dev).float(), 1).cpu().numpy()
    model.train()
    return out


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


# Train.
def train(a, dev):
    d = load_pred(a.oof, ["train"])
    d = d[d.det_score >= a.min_det].reset_index(drop=True)
    if a.limit_images:
        d = d[d.image_filename.isin(sorted(d.image_filename.unique())[:a.limit_images])].reset_index(drop=True)
    t0 = time.time(); graphs = build_graphs(d, a.k, a.radius)
    fold_img = d.groupby("image_filename").fold.first()
    ann = pd.read_csv(ANN_DIR / "train.csv")[["image_filename", "x", "y", "width", "height", "class"]]
    y = np.where(d.y_label >= 0, d.y_label, BG)
    print(f"{len(d)} detection train, {len(graphs)} ảnh ({time.time() - t0:.0f}s dựng đồ thị) | nền {np.mean(y == BG):.1%} | "
          + " ".join(f"{c}:{int((y == i).sum())}" for i, c in enumerate(CLASSES)), flush=True)
    cnt = np.bincount(y, minlength=N_CLS + 1).astype(float)
    cw = torch.as_tensor((cnt.sum() / np.maximum(cnt, 1)) ** a.cw_pow, dtype=torch.float32, device=dev); cw = cw / cw.mean()
    (D_DIR / a.tag).mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    hist = []
    for f in (a.folds or range(N_FOLDS)):
        torch.manual_seed(SEED + f); rng = np.random.default_rng(SEED + f)
        tr = [g for g in graphs if fold_img[g["name"]] != f]; ho = [g for g in graphs if fold_img[g["name"]] == f]
        if not tr or not ho:
            continue
        hi = np.concatenate([g["idx"] for g in ho]); dh = d.iloc[hi].reset_index(drop=True)
        remap = {g["name"]: None for g in ho}
        gts = ann[ann.image_filename.isin(remap)]
        ho_local = []
        off = 0
        for g in ho:                                                                  # chỉ số cục bộ trong dh
            gg = dict(g); gg["idx"] = np.arange(off, off + len(g["idx"])); off += len(g["idx"]); ho_local.append(gg)
        base_map = fold_map(dh, np.exp(np.concatenate([g["base"].numpy() for g in ho])), gts, a)
        print(f"\n== fold {f}: {len(tr)} ảnh train, {len(ho)} ảnh giữ lại | mAP v5 (giữ lại, top-8 α {a.alpha} dedup 8): {base_map:.4f}", flush=True)
        model = DedupGNN(a.d, a.layers).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        best, t0 = base_map, time.time()
        torch.save(dict(state=model.state_dict(), d=a.d, layers=a.layers, k=a.k, radius=a.radius, step=0, map=base_map), D_DIR / a.tag / f"fold{f}.pt")
        step = 0
        for ep in range(a.epochs):
            for i in rng.permutation(len(tr)):
                g = tr[i]
                out = model(g, dev)
                loss = F.cross_entropy(out.float(), g["y"].to(dev), weight=cw) / a.accum
                loss.backward(); step += 1
                if step % a.accum == 0:
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
            m = fold_map(dh, infer(model, ho_local, len(dh), dev), gts, a)
            hist.append(dict(fold=f, epoch=ep + 1, loss=float(loss) * a.accum, map_holdout=m, map_v5=base_map))
            tag = ""
            if m > best:
                best = m; tag = " *"
                torch.save(dict(state=model.state_dict(), d=a.d, layers=a.layers, k=a.k, radius=a.radius, step=ep + 1, map=m), D_DIR / a.tag / f"fold{f}.pt")
            print(f"   epoch {ep + 1}/{a.epochs} loss {float(loss) * a.accum:.3f} | mAP giữ lại {m:.4f} (v5 {base_map:.4f}, {m - base_map:+.4f}) ({time.time() - t0:.0f}s){tag}", flush=True)
        print(f"-> fold {f}: tốt nhất {best:.4f} (v5 {base_map:.4f}, {best - base_map:+.4f})")
        pd.DataFrame(hist).to_csv(RES / f"{a.tag}_history.csv", index=False, float_format="%.4f")
    h = pd.DataFrame(hist)
    if len(h):
        b = h.loc[h.groupby("fold").map_holdout.idxmax()]
        b["best"] = np.maximum(b.map_holdout, b.map_v5)
        print(f"\n== {a.tag}: trung bình {len(b)} fold | mAP giữ lại v5 {b.map_v5.mean():.4f} -> GNN {b.best.mean():.4f} ({(b.best - b.map_v5).mean():+.4f})")


# Dự đoán.
@torch.no_grad()
def predict(a, dev):
    d = load_pred(a.base, a.splits)
    c0 = torch.load(D_DIR / a.tag / "fold0.pt", map_location="cpu", weights_only=False)
    graphs = None if a.base_fold else build_graphs(d, c0["k"], c0["radius"])
    Pj, B5, n = np.zeros((len(d), N_CLS + 1), np.float32), np.zeros((len(d), N_CLS + 1), np.float32), 0
    for f in (a.folds or range(N_FOLDS)):
        ck = torch.load(D_DIR / a.tag / f"fold{f}.pt", map_location="cpu", weights_only=False)
        model = DedupGNN(ck["d"], ck["layers"]).to(dev).eval(); model.load_state_dict(ck["state"])
        if a.base_fold:                                                    # KHỚP ĐẶC TRƯNG: GNN fold f đọc dự đoán của RIÊNG model v5 fold f (như lúc train)
            df = load_pred(a.base_fold.format(f=f), a.splits)
            pos_f = pd.Series(np.arange(len(df)), index=df.node_id.to_numpy())[d.node_id.to_numpy()].to_numpy()
            df = df.iloc[pos_f].reset_index(drop=True)
            gf = build_graphs(df, ck["k"], ck["radius"])
            Pj += infer(model, gf, len(d), dev)
            for g in gf:
                B5[g["idx"]] += np.exp(g["base"].numpy())
        else:
            Pj += infer(model, graphs, len(d), dev)
        n += 1
        print(f"   fold {f}: bước {ck['step']} (mAP giữ lại {ck['map']:.4f}){' · đầu vào ' + a.base_fold.format(f=f) if a.base_fold else ''}", flush=True)
    Pj /= n; B5 /= n
    full = pd.read_csv(WORK / "stage4" / f"pred_{a.base}.csv")
    pos = pd.Series(np.arange(len(full)), index=full.node_id.to_numpy())[d.node_id.to_numpy()].to_numpy()
    O = Pj[:, :N_CLS].sum(1); P = Pj[:, :N_CLS] / np.clip(O[:, None], 1e-8, None)
    L = full[[f"logit_{c}" for c in range(N_CLS)]].to_numpy().copy(); L[pos] = np.log(P + 1e-8)
    full[[f"logit_{c}" for c in range(N_CLS)]] = L
    pl = full.plab.to_numpy().copy(); pl[pos] = O; full["plab"] = pl
    dst = WORK / "stage4" / f"pred_{a.name}.csv"; full.to_csv(dst, index=False, float_format="%.5f")
    v = d.split.to_numpy() == "val"
    if v.any():
        ann = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]
        ann = ann[ann.image_filename.isin(set(d.image_filename[v]))]
        b5 = build_graphs(d[v].reset_index(drop=True), 1, 1.0)
        base9 = np.zeros((v.sum(), N_CLS + 1), np.float32)
        for g in b5:
            base9[g["idx"]] = np.exp(g["base"].numpy())
        dv = d[v].reset_index(drop=True)
        msg = f"   mAP val (top-8 α {a.alpha} dedup 8, KHÔNG τ, không gộp 16 px): v5 (trung bình 5 fold) {fold_map(dv, base9, ann, a):.4f}"
        if a.base_fold:
            msg += f" | v5 trung bình xác suất từng fold {fold_map(dv, B5[v], ann, a):.4f}"
        print(msg + f" -> GNN {fold_map(dv, Pj[v], ann, a):.4f}")
    print(f"-> {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--oof", default="MS_bg_oofall"); t.add_argument("--tag", required=True)
    t.add_argument("--k", type=int, default=30); t.add_argument("--radius", type=float, default=150.0); t.add_argument("--min_det", type=float, default=0.01)
    t.add_argument("--d", type=int, default=96); t.add_argument("--layers", type=int, default=3)
    t.add_argument("--epochs", type=int, default=20); t.add_argument("--accum", type=int, default=8); t.add_argument("--lr", type=float, default=5e-4)
    t.add_argument("--cw_pow", type=float, default=0.5, help="trọng số lớp = (1 / tần suất)^cw_pow (0 = không cân bằng)")
    t.add_argument("--limit_images", type=int, default=0)
    p = sub.add_parser("predict")
    p.add_argument("--base", default="MS_bg"); p.add_argument("--tag", required=True); p.add_argument("--name", required=True)
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--base_fold", default="", help="mẫu tên pred của TỪNG fold v5, ví dụ MS_bg_f{f} (t62 --predict --folds f): GNN fold f đọc đúng model fold f")
    for x in (t, p):
        x.add_argument("--folds", type=int, nargs="*", default=[]); x.add_argument("--device", default="cuda"); x.add_argument("--alpha", type=float, default=1.25)
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    {"train": train, "predict": predict}[a.cmd](a, dev)
