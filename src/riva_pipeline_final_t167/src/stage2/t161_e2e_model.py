"""T161 — MỨC 1: gói pipeline T160 (final 0.22071) thành MỘT model:  ảnh -> danh sách (x, y, lớp, conf).
Không train lại gì: mọi trọng số lấy từ các thí nghiệm đã chạy; một checkpoint gói (export) + một hàm predict.

  CervixE2E(ảnh)
   [1] Co-DETR top1 (jht010312, cố định)            -> box 8 lớp (điểm s_c)          [env codetr / mmcv riêng -> cầu nối subprocess, có cache]
   [2] box -> điểm tế bào (gộp ≤ 8 px, det = max)    -> nút; bỏ det < 0.01
   [3] UNI2-h + LoRA, 5 fold (v5, học trên ảnh train) -> p(c | tb), p_tb, z            (TB 5 fold như t123)
   [4] chọn nút đại diện (gộp ≤ 16 px theo det^1.25 · p_tb, ≤ 150 nút / ảnh)       (t76.select)
   [5] CellposeSAM (cố định)                          -> mask nhân -> hình thái + ngữ cảnh nhân của ảnh
   [6] NuClick (cố định) + Tier66 (Kong)              -> đặc trưng nhân tại điểm
   [7] head của thầy T156h mrel_r_vk, 5 fold           -> q = p(c | tb)                 (Confidence + cổng, hình thái so trong ảnh, ngữ cảnh ảnh, ý kiến v5)
   [8] hợp nhất: logit s′_c = logit s_c + w · (log q_c − TB_c), w = 0.2 (tham số của model, chọn trên val)
   [9] ghi dòng: conf = s′_c, top-8 lớp, box 100, dedup 8 px
Gradient KHÔNG đi qua [1]→[2] (toạ độ điểm) và [5]/[6] (mask, click NuClick không khả vi) — như detector hai tầng (Faster R-CNN): train theo giai đoạn.

Chạy (env riva, từ ~/riva/code, đã source src/riva_env.sh):
  python -u src/stage2/t161_e2e_model.py export  --out $RIVA3_WORK/t161_cervix_e2e.pt
  python -u src/stage2/t161_e2e_model.py predict --bundle $RIVA3_WORK/t161_cervix_e2e.pt --split final --tag t161_final \
         --compare $RIVA3_OUT/t160_head_mrel_r_vk_w0.2/results_final.csv            # phải trùng T160
  python -u src/stage2/t161_e2e_model.py predict --bundle ... --split val --tag t161_val        # mAP val phải ≈ .2500
  python -u src/stage2/t161_e2e_model.py predict --bundle ... --images HSIL_12_patch05.png --no_cache --tag t161_demo   # chạy Co-DETR + CellposeSAM thật
"""
# THƯ VIỆN
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

_S = Path(__file__).resolve().parents[1]
for _p in (_S, _S / "stage1", _S / "stage2", _S / "stage3", _S / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from scipy.spatial import cKDTree   # noqa: E402
from config import WORK, OUT, ANN_DIR, CLASSES, N_FOLDS, images_of, image_path, load_image, load_mask, to_geom   # noqa: E402
from t51_submit import make_rows, official_map   # noqa: E402
from t147_s1_diag import q_raw   # noqa: E402

N_CLS = len(CLASSES); BG = N_CLS
COLS = ["image_filename", "x", "y", "width", "height", "conf", "class"]
LOGIT = [f"logit_{c}" for c in range(N_CLS)]


# ============ [1] Co-DETR (cố định, env riêng) ============
# Cầu nối gọi Co-DETR ở môi trường riêng; ảnh đã chạy rồi thì đọc lại kết quả.
class CoDETRBridge:
    """Co-DETR của đội top1 chạy trong env mmcv riêng -> gọi qua subprocess (infer_codetr.py, đúng tham số run_top1_det.sh).
    cache: top1_raw.csv đã có (val / test / final) -> dùng lại cho ảnh đã chạy (giống hệt T160); --no_cache để chạy thật."""

    def __init__(self, cache=True):
        h = Path(os.environ.get("CODETR_HOME", Path.home() / "riva/codetr")).expanduser()
        self.home, self.env = h, os.environ.get("CODETR_CONDA_ENV", "codetr")
        self.ckpt = Path(os.environ.get("TOP1_CKPT", Path.home() / "riva/top1/RIVA_Track_A_codetr_instance.pth")).expanduser()
        self.cfg = h / "Co-DETR/projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco_instance_isbi_a_final.py"
        self.cache = WORK / "top1_raw.csv" if cache and (WORK / "top1_raw.csv").exists() else None

    def __call__(self, names):
        names = list(dict.fromkeys(names)); got = []
        if self.cache is not None:
            c = pd.read_csv(self.cache); c = c[c.image_filename.isin(names)].drop_duplicates(); got.append(c)
            names = [n for n in names if n not in set(c.image_filename)]
        if names:
            with tempfile.TemporaryDirectory() as td:
                lst, out = Path(td) / "imgs.txt", Path(td) / "raw.csv"
                lst.write_text("".join(f"x\t{n}\t{image_path(n)}\n" for n in names))
                cmd = (f'source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate {self.env} && cd "{self.home}/Co-DETR" && '
                       f'python -u "{_S}/stage1/co-detr/infer_codetr.py" --config "{self.cfg}" --ckpt "{self.ckpt}" --list "{lst}" --out "{out}" '
                       f'--splits x --device cuda:0 --max_per_img 300 --edge_fix')
                print(f"[1] Co-DETR (subprocess, env {self.env}): {len(names)} ảnh", flush=True)
                subprocess.run(["bash", "-lc", cmd], check=True); got.append(pd.read_csv(out))
        return pd.concat(got, ignore_index=True)


# Gộp khung của Co-DETR thành điểm nhân.
def boxes_to_points(raw, r=8.0, max_pts=500):
    """[2] = codetr_points.py: gộp box mọi lớp có tâm ≤ r px (duyệt conf giảm dần), tâm TB theo conf, det = conf lớn nhất; toạ độ hình học."""
    d = raw[raw["class"] < N_CLS].reset_index(drop=True); rows = []
    for f, g in d.groupby("image_filename"):
        g = g.sort_values("conf", ascending=False); xy = g[["x", "y"]].to_numpy(float); s = g.conf.to_numpy(float)
        tr = cKDTree(xy); alive = np.ones(len(g), bool)
        for i in range(len(g)):
            if not alive[i]:
                continue
            nb = [j for j in tr.query_ball_point(xy[i], r) if alive[j]]; alive[nb] = False; w = s[nb]
            rows.append((f, *(w @ xy[nb] / w.sum()), s[i]))
    p = pd.DataFrame(rows, columns=["image_filename", "x", "y", "det_score"]); g = to_geom(p[["x", "y"]].to_numpy()); p["x"], p["y"] = g[:, 0], g[:, 1]
    p = p.sort_values(["image_filename", "det_score"], ascending=[True, False]).groupby("image_filename").head(max_pts).reset_index(drop=True)
    cls = d.copy(); gg = to_geom(cls[["x", "y"]].to_numpy()); cls["x"], cls["y"] = gg[:, 0], gg[:, 1]
    return p, cls.rename(columns={"conf": "score"})[["image_filename", "x", "y", "score", "class"]]


# ============ [3] UNI2-h + LoRA, 5 fold ============
# Một UNI2-h dùng chung cho 5 bộ LoRA.
class UNI2Encoder(nn.Module):
    """Một backbone UNI2-h, 5 bộ LoRA + head (v5); đổi fold = nạp lại LoRA (như t62 --predict)."""

    def __init__(self, meta, states, dev):
        super().__init__()
        import t62_mslora as T62
        from t34_e2e_lora import lora_backbone
        self.T62, self.meta, self.states, self.dev = T62, meta, states, dev
        self.views = T62.parse_views(meta["views"]); T62.NBRM[0], T62.NBRM[1] = float(meta.get("nbr_mask") or 0.0), int(meta.get("nbr_dilate") or 2)
        self.bb = lora_backbone(meta["backbone"], dev, meta["rank"], ckpt=False)
        self.model = T62.MSLoRA(self.bb, len(self.views), bool(meta["hier"]), bool(meta["obj"]), bool(meta.get("obj_mlp")), bool(meta.get("bg"))).to(dev).eval()

    def set_fold(self, f):
        from t34_e2e_lora import reset_lora
        reset_lora(self.bb, self.states[f]["lora"]); self.model.load_state_dict(self.states[f]["heads"], strict=False)

    @torch.no_grad()
    def forward(self, img, xy, lab=None, bs=64):
        from t34_e2e_lora import AMP_DT
        m, T62 = self.model, self.T62; P, O, Z = [], [], []
        for i in range(0, len(xy), bs):
            xs = [x.to(self.dev) for x in T62.make_views(img, xy[i:i + bs], self.views, 0, None, None, lab=lab)]
            with torch.autocast(self.dev.type, dtype=AMP_DT, enabled=self.dev.type == "cuda" and AMP_DT != torch.float32):
                z = m.encode(xs); h = m.norm(z); out = m.cls(h); ob = m.obj(h).squeeze(-1) if m.obj is not None else None
            P.append(T62.leaf_logp(out, m.hier, m.bg).exp().cpu().numpy())
            O.append(torch.sigmoid(ob.float()).cpu().numpy() if ob is not None else np.ones(len(z)))
            Z.append(z.float().cpu().numpy().astype(np.float16))
        P, O = np.concatenate(P), np.concatenate(O)
        if m.bg:                                                              # P = xác suất chung -> p_tb = 1 − p_nền, P = p(c | tb)
            O = P.sum(1); P = P / np.clip(O[:, None], 1e-8, None)
        return P, O, np.concatenate(Z)


# Trung bình kết quả các fold.
def avg_folds(Ps, Os):
    """= t123_avg_folds: TB xác suất CHUNG 9 lớp qua fold."""
    J = sum(o[:, None] * p for p, o in zip(Ps, Os)) / len(Ps); bg = sum(1 - o for o in Os) / len(Os)
    pl = np.clip(1 - bg, 1e-6, 1); return np.log(np.clip(J / pl[:, None], 1e-9, None)), pl


# ============ [5] CellposeSAM (cố định) ============
# Lấy mask nhân (đọc sẵn hoặc chạy CellposeSAM).
class NucleusMasks:
    def __init__(self, cache=True):
        self.cache, self.net = cache, None

    def __call__(self, name, img):
        m = load_mask(name) if self.cache else None
        if m is None:
            if self.net is None:
                from cellpose import models
                self.net = models.CellposeModel(gpu=torch.cuda.is_available())
            print(f"[5] CellposeSAM: {name}", flush=True); m = self.net.eval(img, diameter=None, batch_size=8)[0].astype(np.int32)
        return np.asarray(m)


# Bảng số đo nhân của một ảnh.
def nuclei_table(name, m):
    """= t10_nuclei.py cho một ảnh."""
    from skimage.measure import regionprops_table
    if m.max() == 0:
        return pd.DataFrame(columns=["image_filename", "nuc_id", "area", "cy", "cx", "perimeter", "solidity", "eccentricity", "circularity"])
    t = pd.DataFrame(regionprops_table(m, properties=("label", "area", "centroid", "perimeter", "solidity", "eccentricity")))
    t = t.rename(columns={"label": "nuc_id", "centroid-0": "cy", "centroid-1": "cx"}); t["cx"] += 0.5; t["cy"] += 0.5
    t["circularity"] = (4 * np.pi * t.area / np.maximum(t.perimeter, 1e-6) ** 2).clip(0, 1); t.insert(0, "image_filename", name)
    return t


# Ngữ cảnh mật độ và kích thước nhân trong ảnh.
def ctx_feats_mem(xy, M, nuc):
    """= t90.ctx_feats(K, M) cho một ảnh, bảng nhân truyền vào (không đọc nuclei.csv)."""
    st = json.loads((WORK / "morph_stats.json").read_text()); la = M[:, 0] * st["std"][0] + st["mean"][0]; la[M[:, 6] <= 0] = np.nan
    out = np.full((len(xy), 5), np.nan, np.float32); out[:, 4] = [len(v) - 1 for v in cKDTree(xy).query_ball_point(xy, 100)]
    if len(nuc):
        med = float(np.log(nuc.area.median())); tr = cKDTree(nuc[["cx", "cy"]].to_numpy())
        out[:, 0] = la - med; out[:, 1] = med; out[:, 2] = [len(v) for v in tr.query_ball_point(xy, 50)]; out[:, 3] = [len(v) for v in tr.query_ball_point(xy, 100)]
    return out


# ============ [7] head của thầy, 5 fold ============
# Gói khối hiệu chỉnh cùng phần ghép đặc trưng.
class AdvisorHeads(nn.Module):
    def __init__(self, cks, pca, stats, dev):
        super().__init__()
        from t156_advisor import AdvisorHead
        keys = ("dz", "dm", "dc", "dr", "d", "fuse", "drop", "clip")
        self.heads = nn.ModuleList([AdvisorHead(**{k: c[k] for k in keys if k in c}) for c in cks])
        for h, c in zip(self.heads, cks):
            h.load_state_dict(c["state"])
        self.metas = [{k: v for k, v in c.items() if k != "state"} for c in cks]
        self.pca, self.stats, self.dev = pca, stats, dev
        self.to(dev).eval()

    def feats(self, K, B, Zp, T66, NC, MO, nuc_by, m_rel):
        """= t156_advisor.feats(img_ctx=True) với đặc trưng trong bộ nhớ."""
        from t156_advisor import rstd, rel_in_image
        from t76_gnn_context import softmax
        from t90_group_tree import image_rel
        S = self.stats; Mx = np.concatenate([T66, NC], 1).astype(np.float32)
        Mn, _ = rstd(Mx, S["m"]); NCs = Mn[:, 66:77]
        w = np.clip(softmax(B)[:, :BG].sum(1), 1e-3, None)
        dl, q = rel_in_image(K, Mx, w); dn, _ = rstd(dl, S["d"])
        Mn = np.concatenate(([] if m_rel else [Mn]) + [dn, np.nan_to_num(q - 0.5, nan=0.0)], 1).astype(np.float32)
        A = np.zeros((len(K), 5), np.float32); XY = K[["x", "y"]].to_numpy(float)
        for f, idx in K.groupby("image_filename", sort=False).indices.items():
            A[idx] = ctx_feats_mem(XY[idx], MO[idx], nuc_by.get(f, pd.DataFrame(columns=["cx", "cy", "area"])))
        Rv, _, _ = image_rel(K, B, Zp); X, _ = rstd(np.concatenate([Rv, A], 1), S["r"])
        return Mn, NCs, X

    @torch.no_grad()
    def forward(self, K, folds, T66, NC, MO, nuc_by):
        """folds[f] = (log p(c|tb) v5 fold f, p_tb fold f, z fold f) tại nút đại diện. Trả q = p(c | tb) TB 5 head."""
        from t156_advisor import drop_branches, add_v5, cls_mix, logprior_t, run_model
        from t76_gnn_context import joint_logp, conf_of
        lp = logprior_t(self.dev); Pj = 0
        for f, (head, meta) in enumerate(zip(self.heads, self.metas)):
            Lc, pl, Z = folds[f]
            d = pd.DataFrame(Lc, columns=LOGIT).assign(plab=pl, det_score=K.det_score.to_numpy())
            B = joint_logp(d); C = conf_of(d) / 4
            if meta.get("no_det"):
                C = C[:, :1]
            Zp = ((Z.astype(np.float32) - self.pca["mean"]) @ self.pca["comps"].T).astype(np.float32) if meta.get("pca") else Z.astype(np.float32)
            M, NCs, R = self.feats(K, B, Zp, T66, NC, MO, nuc_by, meta.get("m_rel", False))
            Zp, M, R = drop_branches(meta.get("branches", "zmr"), Zp, M, R)
            if meta.get("v5_in"):
                R = add_v5(R, B)
            L = run_model(head, Zp, M, NCs, C, R, B, lp, np.arange(len(K)), self.dev)
            Pj = Pj + (cls_mix(L, B) if meta.get("cls_only") else np.exp(L - L.max(1, keepdims=True)) / np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True))
        Pj = Pj / len(self.heads); O = Pj[:, :N_CLS].sum(1)
        return Pj[:, :N_CLS] / np.clip(O[:, None], 1e-8, None)


# ============ [8] hợp nhất ============
# HỢP NHẤT: điểm Co-DETR cộng w lần ý kiến của tầng 2.
class OpinionFusion(nn.Module):
    """logit s′_c = logit s_c + w · (log q_c − TB_c log q_c);  w = 0 ⇒ đúng Co-DETR."""

    def __init__(self, w=0.2):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(float(w)))

    @torch.no_grad()
    def forward(self, s, q):
        s = torch.as_tensor(s).clamp(1e-4, 1 - 1e-4); lq = torch.log(torch.as_tensor(q) + 1e-8)
        lq = torch.log_softmax(lq, 1); lq = lq - lq.mean(1, keepdim=True)
        return torch.sigmoid(torch.logit(s) + self.w.to(lq) * lq).numpy()


# ============ model hợp nhất ============
# Bản đóng gói cũ (T161): 5 mô hình v5 và 5 khối hiệu chỉnh train rời.
class CervixE2E(nn.Module):
    def __init__(self, bundle, dev, cache=True):
        super().__init__()
        self.cfg = bundle["cfg"]; self.dev = dev
        self.detector = CoDETRBridge(cache)
        self.encoder = UNI2Encoder(bundle["enc_meta"], bundle["enc_states"], dev)
        self.masks = NucleusMasks(cache)
        self.heads = AdvisorHeads(bundle["heads"], bundle["pca"], bundle["stats"], dev)
        self.fusion = OpinionFusion(bundle["w"])
        self.nuclick = None

    @staticmethod
    def build_bundle(save="ms_bgT1", enc="ms_bgT1", tag="adv_h_mrel_r_vk", w=0.2):
        """Gom MỌI trọng số đã học thành 1 dict (UNI2-h gốc, Co-DETR, NuClick, CellposeSAM là mô hình công khai / của đội khác -> lưu đường dẫn)."""
        from t156_advisor import load_stats
        D = WORK / "t76" / save
        cks = [torch.load(WORK / enc / f"fold{f}.pt", map_location="cpu", weights_only=False) for f in range(N_FOLDS)]
        meta = {k: cks[0].get(k) for k in ("views", "backbone", "rank", "hier", "obj", "obj_mlp", "bg", "nbr_mask", "nbr_dilate")}
        heads = [torch.load(D / tag / f"fold{f}.pt", map_location="cpu", weights_only=False) for f in range(N_FOLDS)]
        pc = np.load(D / tag / "pca.npz")
        return dict(cfg=dict(r_pts=8.0, max_pts=500, min_det=0.01, merge_px=16.0, max_nodes=150, nuclick_scale=0.5, nuclick_J=6.0,
                             topk=8, box=100.0, dedup=8.0, src=dict(enc=enc, head=f"t76/{save}/{tag}"),
                             nuclick_bundle=str(Path(os.environ.get("NUCLICK_BUNDLE", Path.home() / "riva/monai_bundles")).expanduser())),
                    enc_meta=meta, enc_states=[dict(lora=c["lora"], heads=c["heads"]) for c in cks],
                    heads=heads, pca=dict(mean=pc["mean"], comps=pc["comps"]), stats=load_stats(D / tag / "stats.npz"), w=w)

    def predict(self, names, verbose=True):
        from t76_gnn_context import select
        from tier66_kong import scalar_features
        from nuclick_feats import load_nuclick, image_feats
        from features import morph_raw, morph_features
        cf = self.cfg; t0 = time.time(); log = (lambda s: print(f"   {s} ({time.time() - t0:.0f}s)", flush=True)) if verbose else (lambda s: None)
        raw = self.detector(names); cells, raw_cls = boxes_to_points(raw, cf["r_pts"], cf["max_pts"])
        nodes = cells[cells.det_score >= cf["min_det"]].reset_index(drop=True); log(f"[1-2] Co-DETR -> {len(nodes)} nút, {nodes.image_filename.nunique()} ảnh")
        imgs = {n: load_image(n) for n in nodes.image_filename.unique()}; grp = nodes.groupby("image_filename", sort=False).indices; XY = nodes[["x", "y"]].to_numpy()
        T62 = self.encoder.T62; Ps, Os, Zs = [], [], []
        for f in range(N_FOLDS):                                              # [3] UNI2-h LoRA từng fold
            self.encoder.set_fold(f); P = np.zeros((len(nodes), N_CLS)); O = np.zeros(len(nodes)); Z = None
            for n, idx in grp.items():
                lab = T62.mask_image(n) if T62.NBRM[0] > 0 else None
                p, o, z = self.encoder(imgs[n], XY[idx], lab)
                Z = np.zeros((len(nodes), z.shape[1]), np.float16) if Z is None else Z
                P[idx], O[idx], Z[idx] = p, o, z
            Ps.append(P); Os.append(O); Zs.append(Z); log(f"[3] UNI2-h LoRA fold {f}")
        La, pla = avg_folds(Ps, Os)
        d = nodes.assign(plab=pla, y_label=-1)                                # [4] nút đại diện
        keep, _ = select(d, cf["merge_px"], cf["max_nodes"]); ki = np.flatnonzero(keep == np.arange(len(d)))
        K = d.iloc[ki].reset_index(drop=True); log(f"[4] {len(K)} nút đại diện")
        T66 = np.zeros((len(K), 66), np.float32); NC = np.zeros((len(K), 11), np.float32); MO = np.zeros((len(K), 7), np.float32); nuc_by = {}
        if self.nuclick is None:
            self.nuclick = load_nuclick(cf["nuclick_bundle"], self.dev)
        KXY = K[["x", "y"]].to_numpy(float)
        for n, idx in K.groupby("image_filename", sort=False).indices.items():  # [5] mask nhân, [6] Tier66 + NuClick
            img = imgs[n]; m = self.masks(n, img); nuc = nuclei_table(n, m); nuc_by[n] = nuc
            r, h = morph_raw(KXY[idx], m, nuc); MO[idx] = morph_features(r, h)
            T66[idx] = np.nan_to_num(scalar_features(img, KXY[idx])[66], nan=0, posinf=0, neginf=0)
            NC[idx] = image_feats(self.nuclick, self.dev, img, KXY[idx], KXY[idx], cf["nuclick_scale"], cf["nuclick_J"], m)[:, :11]
        log("[5-6] CellposeSAM + Tier66 + NuClick")
        folds = [(np.log(Ps[f][ki] + 1e-8), Os[f][ki], Zs[f][ki]) for f in range(N_FOLDS)]
        q = self.heads(K, folds, T66, NC, MO, nuc_by); log("[7] head của thầy (5 fold)")
        s = q_raw(K, raw_cls); Sp = self.fusion(s, q)                          # [8]
        rows = make_rows(K.assign(det_score=1.0), Sp, cf["topk"], 1.0, cf["box"], 0.0, cf["dedup"]); log(f"[8-9] hợp nhất w = {self.fusion.w.item():.2f} -> {len(rows)} dòng")
        return rows, dict(K=K, s=s, q=q, Sp=Sp)


# So kết quả với file tham chiếu.
def compare(mine, ref):
    a = mine.copy(); b = pd.read_csv(ref)
    for t in (a, b):
        t["xr"], t["yr"] = t.x.round(1), t.y.round(1)
    m = a.merge(b, on=["image_filename", "class", "xr", "yr"], suffixes=("", "_ref"))
    d = np.abs(m.conf - m.conf_ref)
    print(f"[so với {Path(ref).parent.name}] dòng: model {len(a)} | tham chiếu {len(b)} | khớp (ảnh, lớp, toạ độ 0.1 px) {len(m)} "
          f"| |Δconf| TB {d.mean():.2e}, max {d.max():.2e} | corr {np.corrcoef(m.conf, m.conf_ref)[0, 1]:.6f}", flush=True)
    ov = [len(set(m[m['class'] == c].nlargest(100, 'conf').index) & set(m[m['class'] == c].nlargest(100, 'conf_ref').index)) for c in range(N_CLS)]
    print(f"   top-100 mỗi lớp trùng: {ov}", flush=True)


# Lệnh export / predict.
def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export"); e.add_argument("--out", default=str(WORK / "t161_cervix_e2e.pt")); e.add_argument("--w", type=float, default=0.2)
    p = sub.add_parser("predict"); p.add_argument("--bundle", default=str(WORK / "t161_cervix_e2e.pt")); p.add_argument("--split", default="")
    p.add_argument("--images", nargs="*", default=[]); p.add_argument("--tag", default="t161"); p.add_argument("--compare", default="")
    p.add_argument("--no_cache", action="store_true", help="chạy Co-DETR + CellposeSAM thật (không dùng top1_raw.csv / mask có sẵn)")
    p.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.cmd == "export":
        b = CervixE2E.build_bundle(w=a.w); torch.save(b, a.out)
        print(f"-> {a.out} ({Path(a.out).stat().st_size / 2 ** 20:.1f} MB): 5 LoRA + head UNI2-h, 5 head thầy, PCA, thống kê chuẩn hoá, w = {a.w}", flush=True)
        print("=== DONE t161 export", flush=True); return
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    model = CervixE2E(torch.load(a.bundle, map_location="cpu", weights_only=False), dev, cache=not a.no_cache)
    names = a.images or images_of(a.split); print(f"[t161] {len(names)} ảnh | cache {not a.no_cache} | thiết bị {dev}", flush=True)
    rows, _ = model.predict(names)
    d = OUT / a.tag; d.mkdir(parents=True, exist_ok=True); sub_ = rows.reset_index(drop=True).copy(); sub_.insert(0, "id", np.arange(len(sub_)))
    fn = d / ("results_val.csv" if a.split == "val" else "results_final.csv"); sub_.to_csv(fn, index=False); print(f"-> {fn} ({sub_.image_filename.nunique()} ảnh, {len(sub_)} dòng)", flush=True)
    if a.split == "val":
        gt = pd.read_csv(ANN_DIR / "val.csv"); gt = gt[gt.image_filename.isin(set(names))][COLS[:5] + ["class"]]
        print(f"[val] mAP chính thức: {official_map(rows[COLS], gt)['map']:.4f}  (T160 cùng cấu hình: .2500)", flush=True)
    if a.compare:
        compare(rows, a.compare)
    print("=== DONE t161", flush=True)


if __name__ == "__main__":
    main()
