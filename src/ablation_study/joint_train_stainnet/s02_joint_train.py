"""BLOCK 2 (pipeline_2) — HUẤN LUYỆN ĐẦU CUỐI: backbone (UNI2-h, mở khoá vài khối cuối) + mạng đồ thị học CHUNG trong một mô hình.
Trả lời góp ý "mạng đồ thị nên huấn luyện embedding của từng node": gradient của loss phân loại đi qua đồ thị về tận backbone.

Mô hình (mỗi tế bào = một node):
  crop hẹp 100 + crop rộng 300 -> backbone -> [cls, trung bình patch] của mỗi crop, nối lại (4 x embed_dim)
  -> LayerNorm -> Linear -> h0 (hid = 512)                      <- embedding của node, được huấn luyện
  -> 1 lớp GATv2 trên đồ thị kNN (k hàng xóm, đặc trưng cạnh = [khoảng cách, hướng]) -> cộng residual + LayerNorm
  -> MLP -> logits 9 lớp (8 nhãn + 'không nhãn')
  Nhánh phụ: Linear(h0) -> logits 9 lớp CHỈ từ chính tế bào (deep supervision; cũng để biết đồ thị có giúp thật không).
  KHÔNG dùng xác suất giai đoạn 1 làm đầu vào.

Cách huấn luyện (ảnh có ~170 node, không thể đẩy cả ảnh qua ViT-H có gradient):
  - Mỗi bước lấy S tế bào "hạt giống" cân bằng 9 lớp (như s20). Mỗi hạt giống kèm k hàng xóm gần nhất cùng ảnh (ego-graph).
  - Hạt giống đi qua backbone CÓ gradient; hàng xóm đi qua backbone KHÔNG gradient (stop-gradient) rồi qua phần chiếu + attention (có gradient).
  - Chỉ dùng 1 lớp đồ thị: khi đó ego-graph cho kết quả GIỐNG HỆT đồ thị cả ảnh lúc suy luận (không có xấp xỉ).
  - Augmentation: 8 biến thể lật/xoay chung cho cả ego (xoay luôn hướng cạnh), màu chung cả ego, zoom/dịch nhẹ từng crop.
  - --k 0: tắt đồ thị (chỉ backbone + MLP) để làm đối chứng cùng code.
  - --init: khởi tạo backbone từ mô hình s20 đã fine-tune (khuyến nghị, tiết kiệm nhiều epoch).

Chạy (server):
  python -u src/ablation_study/joint_train_stainnet/s01_cache_stain_images.py
  python -u src/ablation_study/joint_train_stainnet/s02_joint_train.py --backbone uni2-h --init $RIVA_WORK/finetune/uni2-h_u4.pt --tag joint_k6
  python -u src/ablation_study/joint_train_stainnet/s02_joint_train.py --backbone uni2-h --init $RIVA_WORK/finetune/uni2-h_u4.pt --k 0 --tag joint_k0     (đối chứng không đồ thị)
Thử nhỏ (máy local 4 GB):
  python -u src/ablation_study/joint_train_stainnet/s01_cache_stain_images.py --nodes_csv nodes_limit.csv
  python -u src/ablation_study/joint_train_stainnet/s02_joint_train.py --backbone uni --nodes_csv nodes_limit.csv --holdout_fold 3 --epochs 1 --steps 3 --seeds 4 --k 4 --val_images 3 --workers 1 --gt all --tag smoke
Kết quả: <RIVA_WORK>/joint/<tag>.pt, <RIVA_OUT>/pipeline_2/<tag>_{log.csv, holdout_pred.csv, holdout_cellonly_pred.csv, per_class.csv}
  holdout_pred.csv cùng định dạng s20 (l0..l7, p_lab) -> chấm bằng s12/s17 như cũ.
"""
import argparse
import math
import time
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from _common import WORK, get_stain_image
from config import OUT, NUM_CLASSES, ID2CLASS, SEED, CROP_SMALL, CROP_LARGE
from s01_preprocess import dihedral_img, dihedral_dir
from s04_crops import crop_pad
from s09_graph import build_knn
from s10_gnn_models import GATv2Layer
from s16_feature_probe import BACKBONES
from s20_finetune import FineTuneNet, load_fp32, to_tensor, norm, report, bg_auc, BG

N9 = NUM_CLASSES + 1


# ---------------- mô hình ----------------
def cell_feats(bb, xn, xw):
    """xn, xw: (B, 3, 224, 224) đã chuẩn hoá -> (B, 4 * embed_dim)."""
    B = len(xn)
    f = bb.feats(torch.cat([xn, xw]))
    return torch.cat([f[:B], f[B:]], 1)


class JointNet(nn.Module):
    def __init__(self, backbone, n_unfreeze, graph=True, hid=512, drop=0.3):
        super().__init__()
        self.bb = FineTuneNet(backbone, n_unfreeze)
        self.bb.head = nn.Identity()
        d4 = 4 * backbone.embed_dim
        self.proj = nn.Sequential(nn.LayerNorm(d4), nn.Dropout(drop), nn.Linear(d4, hid), nn.GELU(), nn.Dropout(drop))
        self.cell_head = nn.Linear(hid, N9)
        self.graph = graph
        if graph:
            self.layer, self.gnorm, self.gdrop = GATv2Layer(hid), nn.LayerNorm(hid), nn.Dropout(drop)
            self.head = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, N9))

    def forward_graph(self, h0, nbr, nmask, ef):
        h = self.gnorm(h0 + self.gdrop(self.layer(h0, nbr, nmask, ef)))
        return self.head(h)

    def trainable_state(self):
        return {n: p.detach().cpu() for n, p in self.named_parameters() if p.requires_grad}


# ---------------- dữ liệu: ego-graph quanh các hạt giống ----------------
class EgoDataset(torch.utils.data.Dataset):
    """Mỗi phần tử = một bước huấn luyện: S hạt giống (cân bằng 9 lớp) + k hàng xóm của mỗi hạt giống, crop đã lật/xoay."""

    def __init__(self, imgs, seeds, steps, S, k, seed):
        self.imgs, self.steps, self.S, self.k, self.seed = imgs, steps, S, k, seed
        self.s_img, self.s_idx, self.s_y = seeds
        self.classes = np.unique(self.s_y)
        self.by_class = {c: np.where(self.s_y == c)[0] for c in self.classes}
        self._knn = {}

    def __len__(self):
        return self.steps

    def knn(self, i):
        if i not in self._knn:
            if len(self._knn) > 64:
                self._knn.clear()
            nbr, nmask, ef = build_knn(self.imgs[i]["xy"], self.k)
            self._knn[i] = (nbr.numpy(), nmask.numpy(), ef.numpy())
        return self._knn[i]

    def crops(self, simg, x, y, v):
        n = dihedral_img(crop_pad(simg, x, y, CROP_SMALL)[0], v)
        w = dihedral_img(crop_pad(simg, x, y, CROP_LARGE)[0], v)
        return n, w

    def __getitem__(self, step):
        rng = np.random.default_rng([self.seed, step])
        k = self.k
        nar_s, wid_s, nar_n, wid_n, nmasks, efs, ys = [], [], [], [], [], [], []
        blank_n = np.full((CROP_SMALL, CROP_SMALL, 3), 255, np.uint8); blank_w = np.full((CROP_LARGE, CROP_LARGE, 3), 255, np.uint8)
        for c in rng.choice(self.classes, self.S):
            j = rng.choice(self.by_class[c]); ii, li = self.s_img[j], self.s_idx[j]
            im = self.imgs[ii]; simg = get_stain_image(im["name"]); xy = im["xy"]; v = int(rng.integers(8))
            n, w = self.crops(simg, xy[li, 0], xy[li, 1], v); nar_s.append(n); wid_s.append(w); ys.append(self.s_y[j])
            if k:
                nbr, nmask, ef = self.knn(ii); nb, nm, e = nbr[li], nmask[li], ef[li].copy()
                e[:, 1:] = dihedral_dir(e[:, 1:], v) * nm[:, None]                      # hướng cạnh xoay cùng ảnh
                for t in range(k):
                    n, w = self.crops(simg, xy[nb[t], 0], xy[nb[t], 1], v) if nm[t] else (blank_n, blank_w)
                    nar_n.append(n); wid_n.append(w)
                nmasks.append(nm); efs.append(e.astype(np.float32))
        out = dict(nar_s=np.stack(nar_s), wid_s=np.stack(wid_s), y=np.array(ys, np.int64))
        if k:
            out.update(nar_n=np.stack(nar_n), wid_n=np.stack(wid_n), nmask=np.stack(nmasks), ef=np.stack(efs))
        return out


def build_tables(nodes, exclude_folds, bg_ratio):
    """imgs: danh sách {name, xy} (mọi node của ảnh: detection + điểm GT thêm vào). seeds: (chỉ số ảnh, chỉ số node, nhãn 0..8)."""
    imgs, s_img, s_idx, s_y = [], [], [], []
    rng = np.random.default_rng(SEED)
    for f, g in nodes.groupby("image_filename", sort=True):
        g = g.reset_index(drop=True)
        if g.fold.iloc[0] in exclude_folds:
            continue
        i = len(imgs); imgs.append(dict(name=f, xy=g[["x", "y"]].to_numpy(np.float32)))
        lab = np.where(g.y_label >= 0)[0]
        s_img += [i] * len(lab); s_idx += lab.tolist(); s_y += g.y_label.to_numpy()[lab].tolist()
        s_img_un = np.where((g.y_label < 0) & (g.source == "det"))[0]
        imgs[-1]["unl"] = s_img_un
    n_lab = len(s_y)
    unl = [(i, j) for i, im in enumerate(imgs) for j in im["unl"]]
    pick = rng.choice(len(unl), min(len(unl), int(round(bg_ratio * n_lab))), replace=False) if unl and bg_ratio > 0 else []
    for p in pick:
        s_img.append(unl[p][0]); s_idx.append(int(unl[p][1])); s_y.append(BG)
    return imgs, (np.array(s_img), np.array(s_idx), np.array(s_y))


# ---------------- augmentation trên GPU (màu chung cả ego, zoom/dịch từng crop) ----------------
def augment_gpu(xn, xw, ego, n_ego):
    M, dev = len(xn), xn.device
    u = lambda *shape, lo, hi: torch.empty(*shape, device=dev).uniform_(lo, hi)
    b, c, sat, g = u(n_ego, 1, 1, 1, lo=.85, hi=1.15)[ego], u(n_ego, 1, 1, 1, lo=.85, hi=1.15)[ego], u(n_ego, 1, 1, 1, lo=.85, hi=1.15)[ego], u(n_ego, 3, 1, 1, lo=.95, hi=1.05)[ego]
    s = u(M, lo=.9, hi=1.1)
    out = []
    for t, shift in ((xn, .12), (xw, .04)):
        tx, ty = u(M, lo=-shift, hi=shift), u(M, lo=-shift, hi=shift)
        theta = torch.zeros(M, 2, 3, device=dev); theta[:, 0, 0] = 1 / s; theta[:, 1, 1] = 1 / s; theta[:, 0, 2] = tx; theta[:, 1, 2] = ty
        t = F.grid_sample(t, F.affine_grid(theta, t.shape, align_corners=False), mode="bilinear", padding_mode="border", align_corners=False)
        t = t * b
        t = (t - t.mean((1, 2, 3), keepdim=True)) * c + t.mean((1, 2, 3), keepdim=True)
        gray = t.mean(1, keepdim=True); t = (t - gray) * sat + gray
        out.append((t * g).clamp(0, 1))
    return out


def feats_nograd(bb, nar, wid, dev, chunk=96):
    out = []
    with torch.no_grad():
        for i in range(0, len(nar), chunk):
            xn, xw = to_tensor(nar[i:i + chunk], dev), to_tensor(wid[i:i + chunk], dev)
            out.append(cell_feats(bb, norm(xn), norm(xw)))
    return torch.cat(out)


def train_step(net, batch, k, dev, aux_w, smooth):
    S = len(batch["y"])
    xs_n, xs_w = to_tensor(batch["nar_s"], dev), to_tensor(batch["wid_s"], dev)
    ego_s = torch.arange(S, device=dev)
    xs_n, xs_w = augment_gpu(xs_n, xs_w, ego_s, S)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        fs = cell_feats(net.bb, norm(xs_n), norm(xs_w))
        if k:
            net.eval(); net.bb.m.eval()                                                       # hàng xóm: không gradient, không dropout
            xn_n, xn_w = to_tensor(batch["nar_n"], dev), to_tensor(batch["wid_n"], dev)
            ego_n = ego_s.repeat_interleave(k)
            xn_n, xn_w = augment_gpu(xn_n, xn_w, ego_n, S)
            with torch.no_grad():
                fn = torch.cat([cell_feats(net.bb, norm(xn_n[i:i + 96]), norm(xn_w[i:i + 96])) for i in range(0, len(xn_n), 96)])
            net.train()
            for blk in net.bb.m.blocks[-net.bb.n_unf:]:
                blk.train()
            f = torch.cat([fs, fn]).float()
        else:
            f = fs.float()
    h0 = net.proj(f)
    y = torch.from_numpy(batch["y"]).to(dev)
    cell = net.cell_head(h0[:S])
    if not k:
        return F.cross_entropy(cell.float(), y, label_smoothing=smooth)
    N = len(h0)
    nbr = torch.arange(N, device=dev)[:, None].repeat(1, k)
    nbr[:S] = S + torch.arange(S, device=dev)[:, None] * k + torch.arange(k, device=dev)[None]
    nmask = torch.zeros(N, k, dtype=torch.bool, device=dev); nmask[:S] = torch.from_numpy(batch["nmask"]).to(dev)
    ef = torch.zeros(N, k, 3, device=dev); ef[:S] = torch.from_numpy(batch["ef"]).to(dev)
    logits = net.forward_graph(h0, nbr, nmask, ef)[:S]
    return F.cross_entropy(logits.float(), y, label_smoothing=smooth) + aux_w * F.cross_entropy(cell.float(), y, label_smoothing=smooth)


# ---------------- suy luận cả ảnh ----------------
@torch.no_grad()
def predict_image_nodes(net, name, xy, dev, k, bs=64):
    """Đồ thị kNN của CẢ ẢNH (mọi node trong xy). Trả (logits đồ thị (N, 9), logits chỉ-tế-bào (N, 9))."""
    net.eval()
    img = get_stain_image(name); xy = np.asarray(xy, np.float32); fs = []
    for i in range(0, len(xy), bs):
        nar = np.stack([crop_pad(img, x, y, CROP_SMALL)[0] for x, y in xy[i:i + bs]])
        wid = np.stack([crop_pad(img, x, y, CROP_LARGE)[0] for x, y in xy[i:i + bs]])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fs.append(cell_feats(net.bb, norm(to_tensor(nar, dev)), norm(to_tensor(wid, dev))).float())
    h0 = net.proj(torch.cat(fs)); cell = net.cell_head(h0)
    if not net.graph:
        return cell.cpu().numpy(), cell.cpu().numpy()
    nbr, nmask, ef = (t.to(dev) for t in build_knn(xy, k))
    return net.forward_graph(h0, nbr, nmask, ef).cpu().numpy(), cell.cpu().numpy()


def eval_images(net, nodes, dev, k, max_images=0):
    """Chỉ số trên các tế bào CÓ NHÃN do detector tạo ra; AUC có nhãn / không nhãn trên mọi detection."""
    names = sorted(nodes.image_filename.unique())
    if max_images:
        names = names[:: max(1, len(names) // max_images)][:max_images]
    ys, lg_g, lg_c, un_y, un_lg = [], [], [], [], []
    for f in names:
        g = nodes[nodes.image_filename == f]
        lg, lc = predict_image_nodes(net, f, g[["x", "y"]].to_numpy(), dev, k)
        det = (g.source == "det").to_numpy(); yl = g.y_label.to_numpy()
        m = det & (yl >= 0)
        ys.append(yl[m]); lg_g.append(lg[m]); lg_c.append(lc[m])
        un_y.append(np.where(yl[det] >= 0, 0, BG)); un_lg.append(lg[det])
    y = np.concatenate(ys); lg_g = np.concatenate(lg_g); lg_c = np.concatenate(lg_c)
    auc = bg_auc(np.concatenate(un_y), np.concatenate(un_lg))
    return y, lg_g, lg_c, auc


def predict_holdout(net, nodes, dev, k):
    rows_g, rows_c = [], []
    for f, g in nodes.groupby("image_filename", sort=True):
        lg, lc = predict_image_nodes(net, f, g[["x", "y"]].to_numpy(), dev, k)
        for lgt, rows in ((lg, rows_g), (lc, rows_c)):
            p9 = torch.softmax(torch.from_numpy(lgt), 1).numpy()
            d = pd.DataFrame({"image_filename": f, "x": g.x.to_numpy(), "y": g.y.to_numpy(), "det_score": g.det_score.to_numpy(),
                              "y_label": g.y_label.to_numpy(), "gt_added": 0, "p_lab": 1 - p9[:, BG]})
            for c in range(NUM_CLASSES):
                d[f"l{c}"] = lgt[:, c]
            rows.append(d)
    return pd.concat(rows_g, ignore_index=True), pd.concat(rows_c, ignore_index=True)


def official_report(ho, gt_name, title):
    from s12_postprocess import logits_to_predictions, to_submission
    from s17_challenge_metric import official, load_gt, restrict_gt, dedup_by_distance
    gts = restrict_gt(load_gt(gt_name), ho, strict=False)
    dd = dedup_by_distance(ho, 15)
    print(f"\nmAP CHÍNH THỨC trên hold-out [{title}] (topk=8, dedup=15, thr=0.001):")
    for lp, cp in ((0, 1), (0, 0.25), (1, 1), (1, 0.5), (1, 0.25)):
        r = official(to_submission(logits_to_predictions(dd, 1.0, 0.001, 8, 1.0, cp, extra_col="p_lab", extra_pow=lp)), gts)
        print(f"  lab_pow={lp} cls_pow={cp} -> mAP {r['map']:.4f} | mAP50 {r['map_50']:.4f} | mAP75 {r['map_75']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="uni2-h", choices=list(BACKBONES))
    ap.add_argument("--nodes_csv", default="nodes.csv")
    ap.add_argument("--init", default="", help="mô hình s20 đã fine-tune (khởi tạo các khối backbone được mở khoá)")
    ap.add_argument("--k", type=int, default=6, help="số hàng xóm mỗi node; 0 = không đồ thị (đối chứng)")
    ap.add_argument("--val_fold", type=int, default=0)
    ap.add_argument("--holdout_fold", type=int, default=-1)
    ap.add_argument("--val_images", type=int, default=30, help="số ảnh của fold kiểm tra dùng chọn mô hình mỗi epoch (0 = tất cả)")
    ap.add_argument("--n_unfreeze", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=250, help="số bước mỗi epoch")
    ap.add_argument("--seeds", type=int, default=24, help="số tế bào hạt giống mỗi bước (mỗi hạt giống kèm k hàng xóm)")
    ap.add_argument("--bg_ratio", type=float, default=1.0)
    ap.add_argument("--hid", type=int, default=512)
    ap.add_argument("--aux_w", type=float, default=0.5, help="trọng số loss của nhánh phụ chỉ-tế-bào")
    ap.add_argument("--lr_backbone", type=float, default=1e-5)
    ap.add_argument("--lr_head", type=float, default=5e-4)
    ap.add_argument("--smooth", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gt", default="val")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(SEED); np.random.seed(SEED)
    tag = a.tag or f"joint_{a.backbone}_k{a.k}"
    odir = OUT / "pipeline_2"; odir.mkdir(parents=True, exist_ok=True); (WORK / "joint").mkdir(exist_ok=True)

    nodes = pd.read_csv(WORK / a.nodes_csv)
    imgs, seeds = build_tables(nodes, (a.val_fold, a.holdout_fold), a.bg_ratio)
    print(f"huấn luyện: {len(imgs)} ảnh, {len(seeds[2])} hạt giống | mẫu mỗi lớp (8 = không nhãn): {np.bincount(seeds[2], minlength=N9).tolist()}")

    t0 = time.time(); bb = load_fp32(a.backbone, dev)
    if a.init:
        sd = {n: v for n, v in torch.load(a.init, map_location="cpu").items() if not n.startswith("head.")}
        tmp = FineTuneNet(bb, a.n_unfreeze); r = tmp.load_state_dict(sd, strict=False)
        print(f"nạp {len(sd)} tensor từ {a.init} (thiếu {len([m for m in r.missing_keys if not m.startswith('head.')])} ngoài đầu phân loại)")
    net = JointNet(bb, a.n_unfreeze, graph=a.k > 0, hid=a.hid).to(dev)
    n_tr = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"nạp {a.backbone} ({time.time() - t0:.0f}s) | tham số huấn luyện {n_tr / 1e6:.0f}M | đồ thị: {'GATv2 1 lớp, k=' + str(a.k) if a.k else 'tắt'}")
    bbp = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith("bb.m.")]
    rest = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("bb.m.")]
    opt = torch.optim.AdamW([{"params": bbp, "lr": a.lr_backbone}, {"params": rest, "lr": a.lr_head}], weight_decay=0.05)
    total = a.epochs * a.steps; warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    val_nodes = nodes[nodes.fold == a.val_fold]
    best, log = -1.0, []
    for ep in range(a.epochs):
        ds = EgoDataset(imgs, seeds, a.steps, a.seeds, a.k, SEED * 1000 + ep)
        dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=a.workers, prefetch_factor=2 if a.workers else None)
        net.train(); losses = []; t0 = time.time()
        for blk in net.bb.m.blocks[: -a.n_unfreeze]:
            blk.eval()
        for batch in dl:
            loss = train_step(net, batch, a.k, dev, a.aux_w, a.smooth)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            losses.append(loss.item())
        y, lg_g, lg_c, auc = eval_images(net, val_nodes, dev, a.k, a.val_images)
        acc, mf1, _ = report(y, lg_g, "", show=False); acc_c, mf1_c, _ = report(y, lg_c, "", show=False)
        print(f"epoch {ep + 1}/{a.epochs} | loss {np.mean(losses):.3f} | kiểm tra: accuracy {acc:.3f} macro-F1 {mf1:.3f} (chỉ-tế-bào: acc {acc_c:.3f} F1 {mf1_c:.3f}) "
              f"AUC(có nhãn/không nhãn) {auc:.3f} | {time.time() - t0:.0f}s", flush=True)
        log.append(dict(epoch=ep + 1, loss=float(np.mean(losses)), val_acc=acc, val_macro_f1=mf1, val_acc_cell=acc_c, val_macro_f1_cell=mf1_c, val_auc_lab=auc))
        if mf1 > best:
            best = mf1; torch.save(net.trainable_state(), WORK / "joint" / f"{tag}.pt")
    pd.DataFrame(log).to_csv(odir / f"{tag}_log.csv", index=False)
    print(f"\nMô hình tốt nhất (macro-F1 kiểm tra {best:.3f}) lưu ở {WORK / 'joint' / (tag + '.pt')}")

    # ---- hold-out ----
    net.load_state_dict(torch.load(WORK / "joint" / f"{tag}.pt"), strict=False)
    ho_nodes = nodes[(nodes.fold == a.holdout_fold) & (nodes.source == "det")]
    if ho_nodes.empty:
        print("Không có node hold-out (fold =", a.holdout_fold, ")"); raise SystemExit
    t0 = time.time(); ho_g, ho_c = predict_holdout(net, ho_nodes, dev, a.k)
    ho_g.to_csv(odir / f"{tag}_holdout_pred.csv", index=False); ho_c.to_csv(odir / f"{tag}_holdout_cellonly_pred.csv", index=False)
    print(f"\nDự đoán hold-out: {len(ho_g)} detection, {ho_g.image_filename.nunique()} ảnh ({time.time() - t0:.0f}s)")
    for name, ho in (("ĐỒ THỊ", ho_g), ("CHỈ TẾ BÀO (nhánh phụ)", ho_c)):
        if name != "ĐỒ THỊ" and a.k == 0:
            continue
        lab = ho[ho.y_label >= 0]
        acc, mf1, tab = report(lab.y_label.to_numpy(), lab[[f"l{c}" for c in range(NUM_CLASSES)]].to_numpy(), f"HOLD-OUT {name}, {len(lab)} tế bào có nhãn đã được detector tìm thấy")
        if name == "ĐỒ THỊ":
            tab.to_csv(odir / f"{tag}_per_class.csv", index=False); print(tab.round(3).to_string(index=False))
        official_report(ho, a.gt, name)
    print("  (lab_pow=1 dùng conf = det_score x softmax9: đã gồm xác suất 'không nhãn')")
