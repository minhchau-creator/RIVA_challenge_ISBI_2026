"""MÔ HÌNH CUỐI GÓI THÀNH MỘT FILE:  ảnh  ->  danh sách (x, y, lớp, conf)  ->  file nộp RIVA Track A.

  CervixE2E.predict(ảnh)                                                  (đánh số đúng như sơ đồ kiến trúc)
   [1] Tầng 1  Co-DETR (đội jht010312, cố định)            -> box 8 lớp, điểm s_c      [env mmcv riêng -> subprocess, có cache]
   [2] Nút     box -> điểm tế bào (gộp ≤ 8 px, det = max), bỏ det < 0,01
   [3] Tầng 2a UNI2-h + LoRA + head v5 (học đầu-cuối)     -> B = log p 9 lớp, z
   [4] Nút     chọn nút đại diện (gộp ≤ 16 px theo det^1,25 · p_tb, ≤ 150 nút / ảnh)
   [5] Tầng 2b mask CellposeSAM -> hình thái + A;  NuClick + Tier66 tại nút -> M, NC  (cố định)
   [6] Tầng 2c khối hiệu chỉnh (học đầu-cuối)            -> q = p(lớp | tế bào)
   [7] Hợp nhất logit s′_c = logit s_c + w · (log q_c − TB_c), w = 0,1
   [8] Đầu ra  top-8 lớp, box 100 px, bỏ trùng 8 px
File gói (t167_cervix_e2e_w01.pt) chỉ chứa phần ĐÃ HỌC: LoRA + head v5 + khối hiệu chỉnh + PCA + thống kê chuẩn hoá + w.
Trọng số UNI2-h gốc / Co-DETR / NuClick / CellposeSAM là của bên khác: chỉ lưu đường dẫn / tên.

Chạy:  python -u src/stage3/cervix_e2e_model.py export  --tag e2e_full --members full_i0 --w 0.1 --out $RIVA3_WORK/t167_cervix_e2e_w01.pt
       python -u src/stage3/cervix_e2e_model.py predict --bundle $RIVA3_WORK/t167_cervix_e2e_w01.pt --split final --tag model_final \
              --compare $RIVA3_OUT/E2E_T167_FULL_w0.1/results_final.csv
       python -u src/stage3/cervix_e2e_model.py predict --bundle ... --images HSIL_12_patch05.png --no_cache --tag demo   # chạy Co-DETR + CellposeSAM thật
"""
import argparse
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
from scipy.spatial import cKDTree

SRC = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(SRC))
from config import WORK, OUT, ANN_DIR, images_of, image_path, load_image, load_mask, to_geom   # noqa: E402
from stage2.stage_2a_uni2h_lora.node_selection import select_nodes   # noqa: E402
from stage2.stage_2a_uni2h_lora.prediction_files import N_CLS, BG   # noqa: E402
from stage2.stage_2a_uni2h_lora.frozen_uni2h_lora import load_lora_weights   # noqa: E402
from stage2.stage_2a_uni2h_lora.uni2h_lora_classifier import ENCODER_META_KEYS, build_from_checkpoint, encode_nodes   # noqa: E402
from stage2.stage_2b_morphology import morphology_formulas as MF   # noqa: E402
from stage2.stage_2b_morphology.in_image_comparison import nucleus_context_one_image   # noqa: E402
from stage2.stage_2b_morphology.compute_morphology_features import branch_inputs   # noqa: E402
from stage2.stage_2c_probability_calibration.calibration_head import CalibrationHead, class_log_prior, compose_q, det_logit, head_inputs, run_head   # noqa: E402
from stage3.logit_fusion import SUBMISSION_COLS, codetr_class_scores, fuse_scores, submission_rows   # noqa: E402
from metric import official_map   # noqa: E402


# =============================================================================================
# [1] Co-DETR (cố định, env mmcv riêng)  và  [2] box -> điểm
# =============================================================================================
class CoDETRBridge:
    """Gọi Co-DETR của đội top-1 qua subprocess (stage1/co-detr/infer_codetr.py, đúng tham số run_codetr.sh).
    cache: <WORK>/top1_raw.csv đã có -> dùng lại cho ảnh đã chạy; cache=False để chạy thật."""

    def __init__(self, cache=True):
        home = Path(os.environ.get("CODETR_HOME", Path.home() / "riva/codetr")).expanduser()
        self.home, self.env = home, os.environ.get("CODETR_CONDA_ENV", "codetr")
        self.ckpt = Path(os.environ.get("TOP1_CKPT", Path.home() / "riva/top1/RIVA_Track_A_codetr_instance.pth")).expanduser()
        self.cfg = home / "Co-DETR/projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco_instance_isbi_a_final.py"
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
                       f'python -u "{SRC}/stage1/co-detr/infer_codetr.py" --config "{self.cfg}" --ckpt "{self.ckpt}" --list "{lst}" --out "{out}" '
                       f'--splits x --device cuda:0 --max_per_img 300 --edge_fix')
                print(f"[1] Co-DETR (subprocess, env {self.env}): {len(names)} ảnh", flush=True)
                subprocess.run(["bash", "-lc", cmd], check=True); got.append(pd.read_csv(out))
        return pd.concat(got, ignore_index=True)


def boxes_to_points(raw, r=8.0, max_pts=500):
    """Gộp box mọi lớp có tâm ≤ r px (duyệt conf giảm dần): tâm = TB theo conf, det = conf lớn nhất; toạ độ hình học.
    Trả (điểm tế bào, box từng lớp đổi tên conf -> score cho bước hợp nhất)."""
    d = raw[raw["class"] < N_CLS].reset_index(drop=True); rows = []
    for name, g in d.groupby("image_filename"):
        g = g.sort_values("conf", ascending=False); xy = g[["x", "y"]].to_numpy(float); s = g.conf.to_numpy(float)
        tree = cKDTree(xy); alive = np.ones(len(g), bool)
        for i in range(len(g)):
            if not alive[i]:
                continue
            near = [j for j in tree.query_ball_point(xy[i], r) if alive[j]]; alive[near] = False; w = s[near]
            rows.append((name, *(w @ xy[near] / w.sum()), s[i]))
    p = pd.DataFrame(rows, columns=["image_filename", "x", "y", "det_score"]); g = to_geom(p[["x", "y"]].to_numpy()); p["x"], p["y"] = g[:, 0], g[:, 1]
    p = p.sort_values(["image_filename", "det_score"], ascending=[True, False]).groupby("image_filename").head(max_pts).reset_index(drop=True)
    cls = d.copy(); gg = to_geom(cls[["x", "y"]].to_numpy()); cls["x"], cls["y"] = gg[:, 0], gg[:, 1]
    return p, cls.rename(columns={"conf": "score"})[["image_filename", "x", "y", "score", "class"]]


class NucleusMasks:
    """Mask nhân CellposeSAM: đọc mask có sẵn (cache) hoặc chạy CellposeSAM."""

    def __init__(self, cache=True):
        self.cache, self.net = cache, None

    def __call__(self, name, image):
        m = load_mask(name) if self.cache else None
        if m is None:
            if self.net is None:
                from cellpose import models
                self.net = models.CellposeModel(gpu=torch.cuda.is_available())
            print(f"[5] CellposeSAM: {name}", flush=True); m = self.net.eval(image, diameter=None, batch_size=8)[0].astype(np.int32)
        return np.asarray(m)


# =============================================================================================
# Mô hình
# =============================================================================================
class CervixE2E(nn.Module):
    """bundle = dict(cfg, enc_meta, members=[dict(lora, v5heads, head, head_meta, pca_mu, pca_W, stats)], w). Thường 1 thành viên."""

    def __init__(self, bundle, dev, cache=True):
        super().__init__()
        self.cfg, self.dev, self.members, self.w = bundle["cfg"], dev, bundle["members"], float(bundle["w"])
        self.detector = CoDETRBridge(cache); self.masks = NucleusMasks(cache); self.nuclick = None
        m0 = self.members[0]
        self.backbone, self.model, self.view, _ = build_from_checkpoint({**bundle["enc_meta"], "lora": m0["lora"], "v5heads": m0["v5heads"]}, dev)
        self.model.eval()
        self.heads = nn.ModuleList()
        for m in self.members:
            h = CalibrationHead(**m["head_meta"]).to(dev).eval(); h.load_state_dict(m["head"]); self.heads.append(h)

    @staticmethod
    def build_bundle(save="ms_bgT1", tag="e2e_full", members=("full_i0",), w=0.1):
        """Gom phần đã học của các checkpoint <WORK>/t76/<save>/<tag>/<member>.pt thành một dict."""
        D = WORK / "t76" / save; cks = [torch.load(D / tag / f"{m}.pt", map_location="cpu", weights_only=False) for m in members]
        bad = [m for m, c in zip(members, cks) if c.get("ablate")]
        if bad:
            raise SystemExit(f"LỖI: {bad} là bản ablation (--ablate), không đóng gói; dùng train_end_to_end.py predict")
        mem = [dict(lora=c["lora"], v5heads=c["v5heads"], head=c["head"], head_meta=c["head_meta"], pca_mu=c["pca_mu"], pca_W=c["pca_W"], stats=c["stats"],
                    src=f"t76/{save}/{tag}/{n}.pt", step=c["step"], init_fold=c.get("init_fold")) for n, c in zip(members, cks)]
        nuclick_bundle = str(Path(os.environ.get("NUCLICK_BUNDLE", Path.home() / "riva/monai_bundles")).expanduser())
        return dict(kind="t167_cervix_e2e", enc_meta={k: cks[0]["enc_meta"].get(k) for k in ENCODER_META_KEYS}, members=mem, w=w,
                    cfg=dict(r_pts=8.0, max_pts=500, min_det=0.01, merge_px=16.0, max_nodes=150, nuclick_scale=0.5, nuclick_J=6.0,
                             topk=8, box=100.0, dedup=8.0, nuclick_bundle=nuclick_bundle))

    def set_member(self, i):
        load_lora_weights(self.backbone, self.members[i]["lora"]); self.model.load_state_dict(self.members[i]["v5heads"], strict=False); self.model.eval()

    def encode(self, images, nodes, bs=64):
        """[3] mọi nút: B (log p 9 lớp) và z."""
        Z, B = encode_nodes(self.model, nodes.image_filename.to_numpy(), nodes[["x", "y"]].to_numpy(np.float64), np.arange(len(nodes)),
                            self.view, self.dev, bs, images=images)
        return B, Z

    def predict(self, names, verbose=True):
        cf = self.cfg; t0 = time.time(); log = (lambda s: print(f"   {s} ({time.time() - t0:.0f}s)", flush=True)) if verbose else (lambda s: None)
        # [1-2] Co-DETR -> điểm tế bào
        cells, raw_cls = boxes_to_points(self.detector(names), cf["r_pts"], cf["max_pts"])
        nodes = cells[cells.det_score >= cf["min_det"]].reset_index(drop=True); log(f"[1-2] Co-DETR -> {len(nodes)} điểm, {nodes.image_filename.nunique()} ảnh")
        images = {n: load_image(n) for n in nodes.image_filename.unique()}
        # [3] tầng 2a
        encoded = []
        for i in range(len(self.members)):
            self.set_member(i); encoded.append(self.encode(images, nodes)); log(f"[3] UNI2-h + LoRA + head v5 (thành viên {i + 1}/{len(self.members)})")
        ptb = np.mean([1 - np.exp(B[:, BG]) for B, _ in encoded], 0)
        # [4] nút đại diện
        keeper, _ = select_nodes(nodes.assign(plab=ptb, y_label=-1), cf["merge_px"], cf["max_nodes"])
        kept = np.flatnonzero(keeper == np.arange(len(nodes)))
        K = nodes.iloc[kept].reset_index(drop=True); log(f"[4] {len(K)} nút đại diện")
        # [5] tầng 2b
        T66 = np.zeros((len(K), 66), np.float32); NC = np.zeros((len(K), 11), np.float32); A = np.zeros((len(K), 5), np.float32)
        if self.nuclick is None:
            self.nuclick = MF.load_nuclick(cf["nuclick_bundle"], self.dev)
        KXY = K[["x", "y"]].to_numpy(float)
        for name, rows in K.groupby("image_filename", sort=False).indices.items():
            image = images[name]; mask = self.masks(name, image); nuclei = MF.nuclei_table(name, mask)
            morph = MF.standardize_cellpose(*MF.cellpose_measurements(KXY[rows], mask, nuclei))
            A[rows] = nucleus_context_one_image(KXY[rows], MF.log_area_from_standardized(morph), nuclei)
            T66[rows] = MF.tier66_features(image, KXY[rows])
            NC[rows] = MF.nuclick_features(self.nuclick, self.dev, image, KXY[rows], KXY[rows], cf["nuclick_scale"], cf["nuclick_J"], mask)[:, :11]
        log("[5] CellposeSAM + Tier66 + NuClick")
        # [6] tầng 2c
        log_prior = class_log_prior(self.dev); ldet = det_logit(K.det_score.to_numpy()); Q = 0
        for (B, Z), member, head in zip(encoded, self.members, self.heads):
            B, Z = B[kept], Z[kept]; Zp = ((Z.astype(np.float32) - member["pca_mu"]) @ member["pca_W"].T).astype(np.float32)
            M, NCs, R78, _ = branch_inputs(K, B, Zp, T66, NC, A, member["stats"])
            R, C = head_inputs(R78, B, ldet)
            Q = Q + compose_q(run_head(head, M, NCs, C, R, B, log_prior, self.dev), B)
        Q = Q / len(self.members); q = Q[:, :N_CLS] / np.clip(Q[:, :N_CLS].sum(1, keepdims=True), 1e-8, None); log("[6] khối hiệu chỉnh")
        # [7-8] hợp nhất + dòng nộp
        s = codetr_class_scores(K, raw_cls); s_fused = fuse_scores(s, q, self.w)
        rows = submission_rows(K, s_fused, cf["topk"], cf["box"], cf["dedup"]); log(f"[7-8] hợp nhất w = {self.w:.2f} -> {len(rows)} dòng")
        return rows, dict(K=K, s=s, q=q, s_fused=s_fused)


def compare(mine, ref):
    """So dòng nộp với một file tham chiếu (khớp theo ảnh, lớp, toạ độ làm tròn 0,1 px)."""
    a = mine.copy(); b = pd.read_csv(ref)
    for t in (a, b):
        t["xr"], t["yr"] = t.x.round(1), t.y.round(1)
    m = a.merge(b, on=["image_filename", "class", "xr", "yr"], suffixes=("", "_ref"))
    d = np.abs(m.conf - m.conf_ref)
    print(f"[so với {Path(ref).parent.name}] dòng: model {len(a)} | tham chiếu {len(b)} | khớp {len(m)} "
          f"| |Δconf| TB {d.mean():.2e}, max {d.max():.2e} | corr {np.corrcoef(m.conf, m.conf_ref)[0, 1]:.6f}", flush=True)
    overlap = [len(set(m[m['class'] == c].nlargest(100, 'conf').index) & set(m[m['class'] == c].nlargest(100, 'conf_ref').index)) for c in range(N_CLS)]
    print(f"   top-100 mỗi lớp trùng: {overlap}", flush=True)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export"); e.add_argument("--save", default="ms_bgT1"); e.add_argument("--tag", default="e2e_full"); e.add_argument("--members", nargs="*", default=["full_i0"])
    e.add_argument("--out", default=str(WORK / "t167_cervix_e2e_w01.pt")); e.add_argument("--w", type=float, default=0.1)
    p = sub.add_parser("predict"); p.add_argument("--bundle", default=str(WORK / "t167_cervix_e2e_w01.pt")); p.add_argument("--split", default="")
    p.add_argument("--images", nargs="*", default=[]); p.add_argument("--limit", type=int, default=0, help="chạy thử: N ảnh đầu của split")
    p.add_argument("--tag", default="t167_model"); p.add_argument("--compare", default="")
    p.add_argument("--no_cache", action="store_true", help="chạy Co-DETR + CellposeSAM thật (không dùng top1_raw.csv / mask có sẵn)"); p.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.cmd == "export":
        if Path(a.out).exists():
            raise SystemExit(f"LỖI: {a.out} đã có — không ghi đè, chọn --out khác")
        b = CervixE2E.build_bundle(a.save, a.tag, a.members, a.w); torch.save(b, a.out)
        print(f"-> {a.out} ({Path(a.out).stat().st_size / 2 ** 20:.1f} MB): {len(b['members'])} thành viên, w = {a.w} | bước {[m['step'] for m in b['members']]}", flush=True)
        print("=== DONE export", flush=True); return
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    model = CervixE2E(torch.load(a.bundle, map_location="cpu", weights_only=False), dev, cache=not a.no_cache)
    names = a.images or images_of(a.split)
    if a.split == "final" and not a.images:                                           # ảnh final trùng val thì bỏ
        names = [n for n in names if n not in set(images_of("val"))]
    names = names[:a.limit] if a.limit else names
    print(f"[model] {len(names)} ảnh | {len(model.members)} thành viên | cache {not a.no_cache} | thiết bị {dev}", flush=True)
    rows, _ = model.predict(names)
    d = OUT / a.tag; d.mkdir(parents=True, exist_ok=True); sub_ = rows[SUBMISSION_COLS].reset_index(drop=True).copy(); sub_.insert(0, "id", np.arange(len(sub_)))
    fn = d / ("results_val.csv" if a.split == "val" else "results_final.csv"); sub_.to_csv(fn, index=False); print(f"-> {fn} ({sub_.image_filename.nunique()} ảnh, {len(sub_)} dòng)", flush=True)
    if a.split == "val":
        gt = pd.read_csv(ANN_DIR / "val.csv"); gt = gt[gt.image_filename.isin(set(names))][SUBMISSION_COLS[:5] + ["class"]]
        print(f"[val] mAP chính thức: {official_map(rows[SUBMISSION_COLS], gt)['map']:.4f}", flush=True)
    if a.compare:
        compare(rows, a.compare)
    print("=== DONE model predict", flush=True)


if __name__ == "__main__":
    main()
