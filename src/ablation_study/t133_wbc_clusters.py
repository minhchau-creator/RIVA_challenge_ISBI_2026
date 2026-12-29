"""T133 · TỰ TÌM CÁC LOẠI TẾ BÀO NỀN (bạch cầu đa nhân trung tính, đại thực bào, lympho, mảnh vụn, tác nhân ...) TRÊN CHÍNH ẢNH RIVA — kế hoạch dự phòng khi
CellViT++ (học trên H&E) không nhìn được ảnh Pap. Không cần nhãn: phân cụm rồi NGƯỜI đặt tên cụm bằng gallery.
1. Ứng viên = mọi nhân CellposeSAM (nuclei.csv) cách mọi điểm GT > --excl px (KHÔNG phải tế bào bác sĩ gán) trong ảnh train + val.
   (Trong ứng viên CÓ tế bào Bethesda thật bị bác sĩ bỏ sót -> chúng thường thành CỤM RIÊNG; cột pct_giong_te_bao_GT giúp nhận ra để đặt tên 'squamous', không tính vào nền viêm.)
2. Embedding UNI2-h (CLS) của crop --crop px quanh nhân (phóng lên 224) + đặc trưng hình thái (diện tích, độ đặc, độ lệch tâm, độ đậm).
3. PCA 64 -> k-means --k cụm (học trên mẫu --fit_n nhân, gán cho mọi nhân).
4. Gallery mỗi cụm (36 crop rộng 96 px, dấu + ở tâm) để NGƯỜI đặt tên; bảng thống kê cụm.
5. TÍN HIỆU NGỮ CẢNH NGAY: với mỗi tế bào GT, đếm số nhân của TỪNG cụm trong bán kính --r px -> AUC tách INFL vs ASCUS / LSIL / NILM theo từng cụm
   (cụm nào đặc trưng cho nền viêm sẽ có AUC INFL cao) — chưa cần biết tên cụm.
Ra: <WORK>/wbc_clusters.csv (mọi ứng viên: ảnh, x, y, cụm) · <OUT>/t133_wbc_clusters/{cluster_XX.png, cluster_stats.csv, cluster_names_TODO.csv, auc_context.csv}
Chạy (GPU):  python -u src/ablation_study/t133_wbc_clusters.py [--k 20] [--crop 64] [--max_imgs 0]
Sau khi đặt tên cụm (sửa cột name trong cluster_names_TODO.csv -> lưu thành cluster_names.csv) -> bước sau gộp cụm theo tên + đặc trưng ngữ cảnh cho t90.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, SEED, CLASSES, load_annotations, load_image, to_geom   # noqa: E402
from features import load_backbone   # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def crop(img, x, y, s):
    H, W = img.shape[:2]; h = s // 2; x0, y0 = int(round(x)) - h, int(round(y)) - h
    out = np.full((s, s, 3), 255, np.uint8); xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
    if xb > xa and yb > ya:
        out[ya - y0:yb - y0, xa - x0:xb - x0] = img[ya:yb, xa:xb]
    return out


def main(a):
    t0 = time.time(); rng = np.random.default_rng(SEED); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ann = load_annotations(); ann = ann[ann.split.isin(["train", "val"])].reset_index(drop=True); gxy = to_geom(ann[["x", "y"]].to_numpy())
    imgs = sorted(ann.image_filename.unique()); imgs = list(rng.permutation(imgs)[: a.max_imgs]) if a.max_imgs else imgs
    nuc = pd.read_csv(WORK / "nuclei.csv", usecols=["image_filename", "cx", "cy", "area", "solidity", "eccentricity"]); nuc = nuc[nuc.image_filename.isin(set(imgs))]
    gt_by = {f: gxy[i] for f, i in ann.groupby("image_filename").indices.items()}; keep = []
    for f, g in nuc.groupby("image_filename"):
        d = cKDTree(gt_by[f]).query(g[["cx", "cy"]].to_numpy())[0] if f in gt_by else np.full(len(g), np.inf); keep.append(g[d > a.excl])
    cand = pd.concat(keep, ignore_index=True); cand = cand[(cand.area >= a.amin) & (cand.area <= a.amax)].reset_index(drop=True)
    print(f"[t133] {len(imgs)} ảnh | ứng viên (nhân cách GT > {a.excl:g} px, {a.amin}–{a.amax} px²): {len(cand)} ({len(cand) / len(imgs):.0f} / ảnh)", flush=True)
    model = load_backbone("uni2-h" if dev.type == "cuda" else "tiny", str(dev)); Z = np.zeros((len(cand), model.num_features), np.float16); dark = np.zeros(len(cand), np.float32)
    idx_by = cand.groupby("image_filename").indices; buf, bi = [], []

    def flush():
        x = torch.from_numpy(np.stack(buf)).permute(0, 3, 1, 2).float().div(255)
        x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
        x = ((x - MEAN) / STD).to(dev, torch.float16 if dev.type == "cuda" else torch.float32)
        with torch.no_grad():
            Z[bi] = model(x).float().cpu().numpy().astype(np.float16)
        buf.clear(); bi.clear()
    for k, (f, idx) in enumerate(idx_by.items()):
        img = load_image(f); gray = img.mean(-1)
        for i in idx:
            c = crop(img, cand.cx[i], cand.cy[i], a.crop); buf.append(c); bi.append(i)
            dark[i] = 255 - gray[int(np.clip(cand.cy[i], 0, 1023)), int(np.clip(cand.cx[i], 0, 1023))]
            if len(buf) >= a.bs:
                flush()
        if (k + 1) % 100 == 0 or k + 1 == len(idx_by):
            print(f"[t133] embedding {k + 1}/{len(idx_by)} ảnh | {(time.time() - t0) / 60:.1f} phút", flush=True)
    if buf:
        flush()
    cand["dark"] = dark
    # tế bào GT (bác sĩ gán) cùng cách crop -> tâm mỗi lớp Bethesda; cụm nào GIỐNG tế bào GT = có thể là tế bào thật bị bỏ sót (không phải bạch cầu / mảnh vụn)
    gs = pd.concat([g.sample(min(len(g), a.gt_per_cls), random_state=SEED) for _, g in ann.groupby("class")]).reset_index(drop=True); ZG = np.zeros((len(gs), Z.shape[1]), np.float32)
    gxy_s = to_geom(gs[["x", "y"]].to_numpy()); gi = np.arange(len(gs))
    for f, ii in pd.Series(gi).groupby(gs.image_filename.to_numpy()).indices.items():
        img = load_image(f); xs = np.stack([crop(img, *gxy_s[gi[j]], a.crop) for j in ii])
        for b0 in range(0, len(xs), a.bs):
            x = torch.from_numpy(xs[b0:b0 + a.bs]).permute(0, 3, 1, 2).float().div(255); x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
            with torch.no_grad():
                ZG[gi[ii[b0:b0 + a.bs]]] = model(((x - MEAN) / STD).to(dev, torch.float16 if dev.type == "cuda" else torch.float32)).float().cpu().numpy()
    gcls = gs["class"].to_numpy()
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    fit = rng.choice(len(cand), min(a.fit_n, len(cand)), replace=False); pca = PCA(64, random_state=SEED).fit(Z[fit].astype(np.float32))
    P = pca.transform(Z.astype(np.float32)); km = KMeans(a.k, n_init=10, random_state=SEED).fit(P[fit]); cand["cluster"] = km.predict(P)
    cand.rename(columns={"cx": "x", "cy": "y"}).to_csv(WORK / "wbc_clusters.csv", index=False, float_format="%.3f")
    od = OUT / "t133_wbc_clusters"; od.mkdir(parents=True, exist_ok=True)
    # ---- AUC ngữ cảnh theo cụm
    by_img = {f: g for f, g in cand.groupby("image_filename")}; cnt = np.zeros((len(ann), a.k), np.float32)
    for f, idx in ann.groupby("image_filename").indices.items():
        g = by_img.get(f)
        if g is None:
            continue
        tr = cKDTree(g[["cx", "cy"]].to_numpy()); cl = g.cluster.to_numpy()
        for i in idx:
            nb = tr.query_ball_point(gxy[i], a.r)
            if nb:
                cnt[i] += np.bincount(cl[nb], minlength=a.k)
    from sklearn.metrics import roc_auc_score
    cname = ann["class"].map(dict(enumerate(CLASSES))).to_numpy(); rows = []
    nz = lambda M: M / np.linalg.norm(M, axis=1, keepdims=True).clip(1e-6)
    cent = nz(np.stack([ZG[gcls == c].mean(0) if (gcls == c).any() else np.zeros(Z.shape[1]) for c in range(len(CLASSES))]))
    zc = nz(Z.astype(np.float32)); sim_all = zc @ cent.T                                                       # cos với tâm từng lớp GT
    gt_sim = nz(ZG) @ cent.T; thr = np.percentile(gt_sim.max(1), 10)                                          # 90 % tế bào GT có max-cos >= thr
    for c in range(a.k):
        g = cand[cand.cluster == c]; r = dict(cluster=c, n=len(g), per_img=len(g) / len(imgs), area_med=g.area.median(), solidity_med=g.solidity.median(),
                                              eccentric_med=g.eccentricity.median(), dark_med=g.dark.median())
        sm = sim_all[(cand.cluster == c).to_numpy()]; r["giong_lop_GT"] = CLASSES[int(np.bincount(sm.argmax(1), minlength=len(CLASSES)).argmax())]
        r["pct_giong_te_bao_GT"] = float(np.mean(sm.max(1) >= thr))                                                # % nhân của cụm trông giống tế bào bác sĩ hay gán
        for o in ("ASCUS", "LSIL", "NILM", "HSIL"):
            m = np.isin(cname, ["INFL", o]); y = (cname[m] == "INFL").astype(int)
            r[f"AUC_INFL_vs_{o}"] = roc_auc_score(y, cnt[m, c]) if y.min() != y.max() else np.nan
        for o in ("NILM", "INFL", "ASCUS", "LSIL", "HSIL", "SCC"):
            r[f"TB_quanh_{o}"] = cnt[cname == o, c].mean()
        rows.append(r)
    S_ = pd.DataFrame(rows); S_.to_csv(od / "cluster_stats.csv", index=False, float_format="%.3f")
    pd.DataFrame(dict(cluster=range(a.k), name="")).to_csv(od / "cluster_names_TODO.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"\n== CỤM (số nhân / ảnh, hình thái trung vị, AUC 'số nhân cụm này trong {a.r:g} px' tách INFL với lớp khác; > .5 = nhiều hơn quanh INFL)\n"
          + S_[["cluster", "per_img", "area_med", "solidity_med", "dark_med", "giong_lop_GT", "pct_giong_te_bao_GT", "AUC_INFL_vs_ASCUS", "AUC_INFL_vs_LSIL", "AUC_INFL_vs_NILM", "AUC_INFL_vs_HSIL"]].round(3).to_string(index=False), flush=True)
    # ---- gallery
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for c in range(a.k):
        g = cand[cand.cluster == c]; g = g.iloc[rng.permutation(len(g))[:36]]; fig, axs = plt.subplots(6, 6, figsize=(9, 9.6))
        for ax in axs.ravel():
            ax.axis("off")
        for ax, (_, r) in zip(axs.ravel(), g.iterrows()):
            ax.imshow(crop(load_image(r.image_filename), r.cx, r.cy, 96)); ax.plot([48], [48], "+", c="lime", ms=9, mew=1.5)
        s = S_.iloc[c]
        fig.suptitle(f"Cụm {c}: {s.per_img:.1f} nhân/ảnh · diện tích {s.area_med:.0f} px² · độ đặc {s.solidity_med:.2f} · giống GT {s.pct_giong_te_bao_GT:.0%} ({s.giong_lop_GT})\nAUC INFL vs ASCUS {s.AUC_INFL_vs_ASCUS:.2f}, vs LSIL {s.AUC_INFL_vs_LSIL:.2f}",
                     fontsize=10)
        fig.tight_layout(); fig.savefig(od / f"cluster_{c:02d}.png", dpi=90); plt.close(fig)
    print(f"\n-> {od} (gallery {a.k} cụm + cluster_stats.csv + cluster_names_TODO.csv) | {(time.time() - t0) / 60:.1f} phút\n=== DONE T133", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--k", type=int, default=20); ap.add_argument("--crop", type=int, default=64)
    ap.add_argument("--excl", type=float, default=25.0); ap.add_argument("--amin", type=int, default=30); ap.add_argument("--amax", type=int, default=3000)
    ap.add_argument("--r", type=float, default=150.0); ap.add_argument("--fit_n", type=int, default=60000); ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--max_imgs", type=int, default=0, help="giới hạn số ảnh (chạy thử)")
    ap.add_argument("--gt_per_cls", type=int, default=400, help="số tế bào GT mỗi lớp dùng làm mốc 'giống tế bào Bethesda'")
    main(ap.parse_args())
