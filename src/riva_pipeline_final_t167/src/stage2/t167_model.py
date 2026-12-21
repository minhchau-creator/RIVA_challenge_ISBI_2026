"""T167 MODEL — MỘT model đầu-cuối dùng được ngay:  ảnh  →  danh sách (x, y, lớp, conf)  →  file nộp RIVA Track A.

Khác T161 (gói 5 v5 + 5 head thầy học RỜI): ở đây UNI2-h + LoRA + head v5 + head thầy là MỘT mạng đã học CHUNG (T167 --full,
một optimizer, một backward, trên MỌI ảnh train) → một checkpoint duy nhất.

  CervixE2E(ảnh)
   [1] Co-DETR top1 (đội jht010312, cố định)          -> box 8 lớp (điểm s_c)            [env mmcv riêng -> subprocess, có cache]
   [2] box -> điểm tế bào (gộp ≤ 8 px, det = max)      -> nút; bỏ det < 0.01
   [3] UNI2-h + LoRA + head v5   (HỌC — T167 full)     -> B = log p 9 lớp, z
   [4] chọn nút đại diện (gộp ≤ 16 px theo det^1.25 · p_tb, ≤ 150 nút / ảnh)
   [5] CellposeSAM (cố định)                           -> mask nhân -> hình thái + ngữ cảnh nhân của ảnh (A)
   [6] NuClick (cố định) + Tier66 (đội Kong)           -> đặc trưng nhân tại nút (M, NC)
   [7] head của thầy             (HỌC — T167 full)     -> q = p(c | tb)
   [8] hợp nhất: logit s′_c = logit s_c + w · (log q_c − TB_c), w = 0.2
   [9] ghi dòng: conf = s′_c, top-8 lớp, box 100, dedup 8 px
Trọng số UNI2-h gốc / Co-DETR / NuClick / CellposeSAM KHÔNG nằm trong file (giấy phép của bên khác): file chỉ lưu đường dẫn / tên.

Chạy (env riva, đã source src/riva_env.sh; xem experiments/run_t167_full.sh):
  python -u src/stage2/t167_model.py export  --tag e2e_full --members full_i0 --out $RIVA3_WORK/t167_cervix_e2e.pt
  python -u src/stage2/t167_model.py predict --bundle $RIVA3_WORK/t167_cervix_e2e.pt --split val   --tag t167_model_val
  python -u src/stage2/t167_model.py predict --bundle $RIVA3_WORK/t167_cervix_e2e.pt --split final --tag t167_model_final \
         --compare $RIVA3_OUT/E2E_T167_FULL_w0.2/results_final.csv
  python -u src/stage2/t167_model.py predict --bundle ... --images HSIL_12_patch05.png --no_cache --tag t167_demo     # chạy Co-DETR + CellposeSAM thật

Dùng trong Python:
  from t167_model import CervixE2E
  m = CervixE2E(torch.load("t167_cervix_e2e.pt", weights_only=False), torch.device("cuda"))
  rows, extra = m.predict(["a.png", "b.png"])          # rows: image_filename, x, y, width, height, conf, class
"""
# THƯ VIỆN
import argparse
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from t167_e2e_train import build_encoder, fwd, ptb_logit_np, N_CLS          # sys.path được t167_e2e_train thêm
from t161_e2e_model import (CoDETRBridge, boxes_to_points, NucleusMasks, nuclei_table, AdvisorHeads, OpinionFusion, compare, COLS)
from config import WORK, OUT, ANN_DIR, images_of, load_image
from t51_submit import make_rows, official_map
from t147_s1_diag import q_raw
from t34_e2e_lora import reset_lora
from t156_advisor import AdvisorHead, add_v5, cls_mix, logprior_t, run_model, BG

ENC_KEYS = ("views", "backbone", "rank", "hier", "obj", "obj_mlp", "bg", "nbr_mask", "nbr_dilate")


# MÔ HÌNH CUỐI: ảnh vào, các dòng nộp ra.
class CervixE2E(nn.Module):
    """bundle = dict(cfg, members=[dict(lora, v5heads, head, head_meta, pca_mu, pca_W, stats)], enc_meta, w).
    Thường 1 thành viên; nhiều thành viên = cùng kiến trúc, khởi tạo khác (TB q như TB fold) — vẫn 1 file, 1 lệnh predict."""

    # Khởi tạo: nạp UNI2-h, khối hiệu chỉnh, cầu nối Co-DETR.
    def __init__(self, bundle, dev, cache=True):
        super().__init__()
        self.cfg, self.dev, self.members = bundle["cfg"], dev, bundle["members"]
        self.detector = CoDETRBridge(cache); self.masks = NucleusMasks(cache); self.fusion = OpinionFusion(bundle["w"]); self.nuclick = None
        m0 = self.members[0]
        self.bb, self.model, self.views, _ = build_encoder({**bundle["enc_meta"], "lora": m0["lora"], "v5heads": m0["v5heads"]}, dev, train=False)
        self.model.eval()
        self.heads = nn.ModuleList()
        for m in self.members:
            h = AdvisorHead(**m["head_meta"]).to(dev).eval(); h.load_state_dict(m["head"]); self.heads.append(h)

    # Đóng gói mọi trọng số đã học vào một file.
    @staticmethod
    def build_bundle(save="ms_bgT1", tag="e2e_full", members=("full_i0",), w=0.2):
        D = WORK / "t76" / save; cks = [torch.load(D / tag / f"{m}.pt", map_location="cpu", weights_only=False) for m in members]
        bad = [m for m, c in zip(members, cks) if c.get("ablate")]
        if bad:   # T169: bản ablation (tắt nhánh) không đóng gói được — CervixE2E luôn chạy đủ nhánh
            raise SystemExit(f"LỖI: {bad} là bản ablation --ablate, không xuất bundle; dùng t167_e2e_train.py predict --full")
        mem = [dict(lora=c["lora"], v5heads=c["v5heads"], head=c["head"], head_meta=c["head_meta"], pca_mu=c["pca_mu"], pca_W=c["pca_W"], stats=c["stats"],
                    src=f"t76/{save}/{tag}/{n}.pt", step=c["step"], init_fold=c.get("init_fold")) for n, c in zip(members, cks)]
        return dict(kind="t167_cervix_e2e", enc_meta={k: cks[0]["enc_meta"].get(k) for k in ENC_KEYS}, members=mem, w=w,
                    cfg=dict(r_pts=8.0, max_pts=500, min_det=0.01, merge_px=16.0, max_nodes=150, nuclick_scale=0.5, nuclick_J=6.0, topk=8, box=100.0, dedup=8.0,
                             nuclick_bundle=str(Path(__import__("os").environ.get("NUCLICK_BUNDLE", Path.home() / "riva/monai_bundles")).expanduser())))

    # Nạp trọng số của một thành viên.
    def set_member(self, i):
        reset_lora(self.bb, self.members[i]["lora"]); self.model.load_state_dict(self.members[i]["v5heads"], strict=False); self.model.eval()

    # Tính đặc trưng z và ý kiến v5 cho mọi nút.
    @torch.no_grad()
    def encode(self, imgs, nodes, bs=64):
        """[3] mọi nút: B (log p 9 lớp của head v5) và z (UNI2-h + LoRA)."""
        T62 = __import__("t62_mslora"); XY = nodes[["x", "y"]].to_numpy(np.float64); B = np.zeros((len(nodes), N_CLS + 1), np.float32); Z = None
        for n, idx in nodes.groupby("image_filename", sort=False).indices.items():
            lab = T62.mask_image(n) if T62.NBRM[0] > 0 else None
            for i in range(0, len(idx), bs):
                p = idx[i:i + bs]; xs = [x.to(self.dev) for x in T62.make_views(imgs[n], XY[p], self.views, 0, None, None, None, lab)]
                z, b = fwd(self.model, xs, self.dev)
                Z = np.zeros((len(nodes), z.shape[1]), np.float16) if Z is None else Z
                Z[p] = z.cpu().numpy().astype(np.float16); B[p] = b.cpu().numpy()
        return B, Z

    # DỰ ĐOÁN theo 9 bước, đánh số [1] đến [9] trong code.
    def predict(self, names, verbose=True):
        from t76_gnn_context import select
        from tier66_kong import scalar_features
        from nuclick_feats import load_nuclick, image_feats
        from features import morph_raw, morph_features
        cf = self.cfg; t0 = time.time(); log = (lambda s: print(f"   {s} ({time.time() - t0:.0f}s)", flush=True)) if verbose else (lambda s: None)
        raw = self.detector(names); cells, raw_cls = boxes_to_points(raw, cf["r_pts"], cf["max_pts"])                       # [1-2]
        nodes = cells[cells.det_score >= cf["min_det"]].reset_index(drop=True); log(f"[1-2] Co-DETR -> {len(nodes)} nút, {nodes.image_filename.nunique()} ảnh")
        imgs = {n: load_image(n) for n in nodes.image_filename.unique()}
        enc = []
        for i in range(len(self.members)):                                                                                   # [3]
            self.set_member(i); enc.append(self.encode(imgs, nodes)); log(f"[3] UNI2-h + LoRA + head v5 (thành viên {i + 1}/{len(self.members)})")
        ptb = np.mean([1 - np.exp(B[:, BG]) for B, _ in enc], 0)
        keep, _ = select(nodes.assign(plab=ptb, y_label=-1), cf["merge_px"], cf["max_nodes"]); ki = np.flatnonzero(keep == np.arange(len(nodes)))   # [4]
        K = nodes.iloc[ki].reset_index(drop=True); log(f"[4] {len(K)} nút đại diện")
        T66 = np.zeros((len(K), 66), np.float32); NC = np.zeros((len(K), 11), np.float32); MO = np.zeros((len(K), 7), np.float32); nuc_by = {}
        if self.nuclick is None:
            self.nuclick = load_nuclick(cf["nuclick_bundle"], self.dev)
        KXY = K[["x", "y"]].to_numpy(float)
        for n, idx in K.groupby("image_filename", sort=False).indices.items():                                                # [5-6]
            img = imgs[n]; m = self.masks(n, img); nuc = nuclei_table(n, m); nuc_by[n] = nuc
            r, h = morph_raw(KXY[idx], m, nuc); MO[idx] = morph_features(r, h)
            T66[idx] = np.nan_to_num(scalar_features(img, KXY[idx])[66], nan=0, posinf=0, neginf=0)
            NC[idx] = image_feats(self.nuclick, self.dev, img, KXY[idx], KXY[idx], cf["nuclick_scale"], cf["nuclick_J"], m)[:, :11]
        log("[5-6] CellposeSAM + Tier66 + NuClick")
        lp = logprior_t(self.dev); det = np.clip(K.det_score.to_numpy(np.float64), 1e-6, 1 - 1e-6); ldet = np.log(det / (1 - det)).astype(np.float32); Q = 0
        for (B, Z), mem, head in zip(enc, self.members, self.heads):                                                           # [7]
            B, Z = B[ki], Z[ki]; Zp = ((Z.astype(np.float32) - mem["pca_mu"]) @ mem["pca_W"].T).astype(np.float32)
            Mn, NCs, R = AdvisorHeads.feats(types.SimpleNamespace(stats=mem["stats"]), K, B, Zp, T66, NC, MO, nuc_by, True)   # = t156 feats(img_ctx, m_rel), trong bộ nhớ
            R = add_v5(R, B); C = np.stack([ptb_logit_np(B), ldet], 1) / 4
            L = run_model(head, np.zeros((len(K), mem["head_meta"]["dz"]), np.float32), Mn, NCs, C, R, B, lp, np.arange(len(K)), self.dev)
            Q = Q + cls_mix(L, B)
        Q = Q / len(self.members); q = Q[:, :N_CLS] / np.clip(Q[:, :N_CLS].sum(1, keepdims=True), 1e-8, None); log("[7] head của thầy")
        s = q_raw(K, raw_cls); Sp = self.fusion(s, q)                                                                          # [8]
        rows = make_rows(K.assign(det_score=1.0), Sp, cf["topk"], 1.0, cf["box"], 0.0, cf["dedup"]); log(f"[8-9] hợp nhất w = {self.fusion.w.item():.2f} -> {len(rows)} dòng")
        return rows, dict(K=K, s=s, q=q, Sp=Sp)


# Lệnh 'export' để đóng gói, 'predict' để tạo file nộp.
def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export"); e.add_argument("--save", default="ms_bgT1"); e.add_argument("--tag", default="e2e_full"); e.add_argument("--members", nargs="*", default=["full_i0"])
    e.add_argument("--out", default=str(WORK / "t167_cervix_e2e.pt")); e.add_argument("--w", type=float, default=0.2)
    p = sub.add_parser("predict"); p.add_argument("--bundle", default=str(WORK / "t167_cervix_e2e.pt")); p.add_argument("--split", default="")
    p.add_argument("--images", nargs="*", default=[]); p.add_argument("--limit", type=int, default=0, help="chạy thử: N ảnh đầu của split")
    p.add_argument("--tag", default="t167_model"); p.add_argument("--compare", default="")
    p.add_argument("--no_cache", action="store_true", help="chạy Co-DETR + CellposeSAM thật (không dùng top1_raw.csv / mask có sẵn)"); p.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.cmd == "export":
        b = CervixE2E.build_bundle(a.save, a.tag, a.members, a.w); torch.save(b, a.out)
        print(f"-> {a.out} ({Path(a.out).stat().st_size / 2 ** 20:.1f} MB): {len(b['members'])} thành viên (LoRA + head v5 + head thầy + PCA + thống kê), w = {a.w} "
              f"| bước {[m['step'] for m in b['members']]}", flush=True)
        print("=== DONE t167 export", flush=True); return
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    model = CervixE2E(torch.load(a.bundle, map_location="cpu", weights_only=False), dev, cache=not a.no_cache)
    names = a.images or images_of(a.split)
    if a.split == "final" and not a.images:                                   # như T160: ảnh final trùng val thì bỏ
        names = [n for n in names if n not in set(images_of("val"))]
    names = names[:a.limit] if a.limit else names
    print(f"[t167 model] {len(names)} ảnh | {len(model.members)} thành viên | cache {not a.no_cache} | thiết bị {dev}", flush=True)
    rows, _ = model.predict(names)
    d = OUT / a.tag; d.mkdir(parents=True, exist_ok=True); sub_ = rows[COLS].reset_index(drop=True).copy(); sub_.insert(0, "id", np.arange(len(sub_)))
    fn = d / ("results_val.csv" if a.split == "val" else "results_final.csv"); sub_.to_csv(fn, index=False); print(f"-> {fn} ({sub_.image_filename.nunique()} ảnh, {len(sub_)} dòng)", flush=True)
    if a.split == "val":
        gt = pd.read_csv(ANN_DIR / "val.csv"); gt = gt[gt.image_filename.isin(set(names))][COLS[:5] + ["class"]]
        print(f"[val] mAP chính thức: {official_map(rows[COLS], gt)['map']:.4f}  (học rời T160: .2500)", flush=True)
    if a.compare:
        compare(rows, a.compare)
    print("=== DONE t167 model", flush=True)


if __name__ == "__main__":
    main()
