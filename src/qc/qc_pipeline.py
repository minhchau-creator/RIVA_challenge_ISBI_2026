"""QC 2 lớp cho ảnh RIVA (nhanh, CPU, KHÔNG cần nhãn QC) — dùng lại tài nguyên có sẵn: ảnh, mask nhân CellposeSAM, YOLOv26 RIVA (checkpoints/yolov26_riva_ultrlytics.pt), (tuỳ chọn) xác suất lớp v5/v6.

LỚP 1 · ẢNH SCAN đủ tốt cho model?   (mỗi ảnh; chia lưới ô 128 px, chỉ tính ô có mẫu)
  focus_lap   : median var(Laplacian) trên các ô có mẫu                    -> mờ / lệch tiêu cự
  blur_frac   : tỉ lệ ô có mẫu bị mờ (var Lap < phân vị 5% ô tham chiếu)    -> mờ cục bộ
  edge_nuc    : độ sắc biên nhân = gradient tại biên mask / tương phản trong-ngoài nhân (không phụ thuộc độ đậm nhuộm)
  bright, clip, dark : độ sáng trung bình, tỉ lệ pixel cháy (≥250 cả 3 kênh trong vùng mẫu), tỉ lệ pixel quá tối
  noise       : σ nhiễu ước lượng (Immerkær, Laplacian 3×3)
  stain_dist  : khoảng cách Mahalanobis màu nhân (Lab trung bình + OD) tới phân bố tham chiếu -> nhuộm / scanner lạ
LỚP 2 · MẪU đủ chất lượng?   (mỗi ảnh + gộp theo slide)
  n_nuc, n_det    : số nhân CellposeSAM / số tế bào YOLO             -> ít tế bào
  tissue_frac     : tỉ lệ diện tích có mẫu                               -> ảnh trống
  small_frac      : tỉ lệ nhân nhỏ (≈ bạch cầu / viêm)                    -> che bởi viêm
  crowd_frac      : tỉ lệ nhân có ≥ 6 nhân lân cận trong 40 px            -> chồng lấp / mẫu dày
  blood_frac      : tỉ lệ vùng mẫu màu đỏ-cam (hồng cầu)                  -> che bởi máu
  obscured        : tỉ lệ vùng mẫu bị che ≈ blood + vùng cụm nhân nhỏ     -> luật TBS "che > 75% -> không đạt"
  n_abn           : số tế bào bất thường (nhãn GT train/val; test/final: hộp YOLO lớp bất thường conf ≥ 0.4; + --pred v5/v6 nếu có) -> luật TBS "có bất thường -> luôn đạt"
                    (chỉ cứu cờ MẪU; ảnh scan hỏng vẫn hỏng)
NGƯỠNG: không có nhãn bác sĩ -> lấy từ phân bố ảnh tham chiếu (train + val, coi là đạt): xấu hơn phân vị 1% / 99% (nới 25%) theo chiều xấu = cờ;
        cộng ngưỡng tuyệt đối cho lớp mẫu (ít nhân < --min_nuc, che > 0.75). Khi có nhãn bác sĩ: thay bằng XGBoost / logistic trên cùng bảng đặc trưng.
KIỂM CHỨNG nhanh (không nhãn):
  --synth N : làm hỏng N ảnh val (mờ, tối/sáng, nhiễu, lệch màu, che trắng) -> tỉ lệ bắt được từng kiểu hỏng + tỉ lệ báo nhầm trên ảnh sạch
  --eval    : ảnh val — recall điểm YOLO trên GT (≤ 30 px) giữa ảnh ĐẠT / CỜ + tương quan Spearman đặc trưng ↔ recall (giá trị QC cho model)
Ra: <RIVA3_OUT>/qc/qc_image.csv, qc_slide.csv, qc_ref.json, qc_synth.csv, qc_eval.txt, qc_worst.png
Chạy: python -u src/qc/qc_pipeline.py --splits train val test final --synth 40 --eval [--yolo <ckpt>] [--pred pred_X.csv]
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import OUT, WORK, CLASSES, images_of, load_image, load_mask, load_annotations, slide_of   # noqa: E402

T = 128                       # cạnh ô lưới
Q, M = 1.0, 0.25              # biên cờ = phân vị Q% / (100−Q)% của ảnh tham chiếu, nới thêm M × (khoảng tới median) — chịu được đuôi dài
SMALL_AREA = 120              # px² — nhân nhỏ hơn: bạch cầu / mảnh vụn
ABN = [CLASSES.index(c) for c in ("ASCUS", "LSIL", "HSIL", "ASCH", "SCC")]
# chiều "xấu" của từng đặc trưng lớp ảnh: -1 = thấp là xấu, +1 = cao là xấu, 0 = cả hai
SCAN = {"focus_lap": -1, "blur_frac": +1, "edge_nuc": -1, "bright": 0, "clip": +1, "dark": +1, "noise": +1, "stain_dist": +1}
SPEC = {"n_nuc": -1, "tissue_frac": -1, "small_frac": +1, "crowd_frac": +1, "blood_frac": +1}


def tissue_mask(rgb):
    """Vùng có mẫu: không phải nền trắng (bão hoà thấp và sáng)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = (hsv[..., 1] > 20) | (hsv[..., 2] < 200)
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0


def od(rgb):
    return -np.log(np.clip(rgb.astype(np.float32) + 1, 1, 256) / 256)


def scan_feats(rgb, mask, tis, lap_thr=None):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    H, W = g.shape; tv = []
    for y in range(0, H - T + 1, T):
        for x in range(0, W - T + 1, T):
            if tis[y:y + T, x:x + T].mean() > 0.3:
                tv.append(lap[y:y + T, x:x + T].var())
    tv = np.array(tv) if tv else np.array([np.nan])
    f = dict(focus_lap=float(np.nanmedian(tv)), _tile_lap=tv)
    f["blur_frac"] = float(np.mean(tv < lap_thr)) if lap_thr is not None else np.nan
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1); gm = np.hypot(gx, gy)
    if mask is not None and mask.max() > 0:
        nuc = mask > 0
        bd = nuc ^ cv2.erode(nuc.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        ring = cv2.dilate(nuc.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~nuc
        contrast = abs(float(g[ring].mean()) - float(g[nuc].mean())) + 1.0
        f["edge_nuc"] = float(gm[bd].mean()) / contrast
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[nuc].astype(np.float32).mean(0)
        f.update(stain_L=lab[0], stain_a=lab[1], stain_b=lab[2], stain_od=float(od(rgb[nuc]).mean()))
    else:
        f.update(edge_nuc=np.nan, stain_L=np.nan, stain_a=np.nan, stain_b=np.nan, stain_od=np.nan)
    t = tis if tis.any() else np.ones_like(tis)
    f["bright"] = float(g[t].mean())
    f["clip"] = float((rgb[t] >= 250).all(1).mean())
    f["dark"] = float((g[t] < 30).mean())
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)          # Immerkær 1996: σ nhiễu nhanh, không cần thư viện
    f["noise"] = float(np.sqrt(np.pi / 2) * np.abs(cv2.filter2D(g.astype(np.float32), -1, k)[1:-1, 1:-1]).mean() / 6)
    return f


def spec_feats(rgb, mask, tis, det_xy=None):
    f = dict(tissue_frac=float(tis.mean()))
    if mask is not None and mask.max() > 0:
        ids, area = np.unique(mask[mask > 0], return_counts=True)
        ys, xs = np.nonzero(mask)
        cy = np.bincount(mask[ys, xs], ys, minlength=mask.max() + 1)[ids] / area
        cx = np.bincount(mask[ys, xs], xs, minlength=mask.max() + 1)[ids] / area
        P = np.c_[cx, cy]; small = area < SMALL_AREA
        from scipy.spatial import cKDTree
        nb = np.array([len(v) - 1 for v in cKDTree(P).query_ball_point(P, 40)])
        f.update(n_nuc=int(len(ids)), small_frac=float(small.mean()), crowd_frac=float((nb >= 6).mean()))
        sm = np.isin(mask, ids[small & (nb >= 3)])                     # cụm nhân nhỏ = ổ viêm
        infl_area = cv2.dilate(sm.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    else:
        f.update(n_nuc=0, small_frac=np.nan, crowd_frac=np.nan); infl_area = np.zeros_like(tis)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    blood = tis & ((hsv[..., 0] < 12) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 60) & (hsv[..., 2] > 80)
    f["blood_frac"] = float(blood.sum() / max(tis.sum(), 1))
    f["obscured"] = float(((blood | infl_area) & tis).sum() / max(tis.sum(), 1))
    f["n_det"] = int(len(det_xy)) if det_xy is not None else np.nan
    return f


def _one(args):
    name, split, lap_thr, det_xy = args
    try:
        rgb = load_image(name); mask = load_mask(name)
        if mask is not None and mask.shape != rgb.shape[:2]:
            mask = cv2.resize(mask.astype(np.int32), rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        tis = tissue_mask(rgb)
        f = scan_feats(rgb, mask, tis, lap_thr); f.update(spec_feats(rgb, mask, tis, det_xy))
        f.update(image_filename=name, split=split, has_mask=mask is not None); return f
    except Exception as e:   # noqa: BLE001
        return dict(image_filename=name, split=split, error=str(e)[:200])


def robust_bounds(R, cols):
    b = {}
    for c, d in cols.items():
        x = R[c].dropna().to_numpy(float)
        if len(x) == 0:
            continue
        ql, med, qh = np.percentile(x, [Q, 50, 100 - Q])
        b[c] = dict(dir=d, med=float(med), lo=float(ql - M * (med - ql)) if d <= 0 else None, hi=float(qh + M * (qh - med)) if d >= 0 else None)
    return b


def flag(D, bounds, prefix):
    reasons = [[] for _ in range(len(D))]
    for c, b in bounds.items():
        x = D[c].to_numpy(float)
        bad = np.zeros(len(D), bool)
        if b["lo"] is not None:
            bad |= x < b["lo"]
        if b["hi"] is not None:
            bad |= x > b["hi"]
        for i in np.nonzero(bad)[0]:
            reasons[i].append(f"{c}{'↓' if b['lo'] is not None and x[i] < b['lo'] else '↑'}")
    D[f"{prefix}_reasons"] = [";".join(r) for r in reasons]; D[f"{prefix}_ok"] = [len(r) == 0 for r in reasons]


def stain_fit(R):
    cols = ["stain_L", "stain_a", "stain_b", "stain_od"]; X = R[cols].dropna().to_numpy(float)
    mu = X.mean(0); C = np.cov(X.T) + 1e-6 * np.eye(len(cols)); return dict(cols=cols, mu=mu.tolist(), icov=np.linalg.inv(C).tolist())


def stain_dist(D, st):
    X = D[st["cols"]].to_numpy(float) - np.array(st["mu"]); return np.sqrt(np.einsum("ij,jk,ik->i", X, np.array(st["icov"]), X))


def run_yolo(ckpt, names, imgsz, cache):
    """YOLO (ultralytics) trên mọi ảnh -> tâm hộp + conf + lớp; lưu cache csv (chạy lại thì đọc cache)."""
    if cache.exists():
        d = pd.read_csv(cache)
        if d.image_filename.nunique() >= 0.95 * len(names):        # (ảnh không có hộp nào không xuất hiện trong csv)
            print(f"[qc] YOLO: đọc cache {cache.name}", flush=True); return d
    from ultralytics import YOLO
    import torch
    m = YOLO(ckpt); sz = imgsz or int(m.ckpt.get("train_args", {}).get("imgsz", 640)); dev = 0 if torch.cuda.is_available() else "cpu"
    print(f"[qc] YOLO {Path(ckpt).name}: lớp {m.names}, imgsz {sz}, thiết bị {dev}, {len(names)} ảnh", flush=True)
    rows = []
    for i in range(0, len(names), 16):
        batch = names[i:i + 16]
        for n, r in zip(batch, m.predict([np.ascontiguousarray(load_image(n)[..., ::-1]) for n in batch], imgsz=sz, conf=0.05, iou=0.5, max_det=500, device=dev, half=dev != "cpu", verbose=False)):
            b = r.boxes; xy = b.xywh[:, :2].cpu().numpy()
            for (x, y), c, k in zip(xy, b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)):
                rows.append((n, float(x), float(y), float(c), m.names[k]))
        if (i // 16) % 10 == 0:
            print(f"   YOLO {min(i + 16, len(names))}/{len(names)}", flush=True)
    d = pd.DataFrame(rows, columns=["image_filename", "x", "y", "det_score", "cls_name"]); d.to_csv(cache, index=False, float_format="%.3f")
    print(f"   -> {cache}", flush=True); return d


def run_features(items, workers):
    with Pool(workers) as p:
        out = []
        for i, r in enumerate(p.imap(_one, items, chunksize=4)):
            out.append(r)
            if (i + 1) % 100 == 0 or i + 1 == len(items):
                print(f"   {i + 1}/{len(items)} ảnh", flush=True)
    return out


def degrade(rgb, kind, rng):
    if kind == "clean":
        return rgb
    if kind.startswith("blur"):
        s = float(kind[4:]); return cv2.GaussianBlur(rgb, (0, 0), s)
    if kind == "dark":
        return np.clip(rgb * 0.55, 0, 255).astype(np.uint8)
    if kind == "bright":
        return np.clip(rgb.astype(np.float32) * 1.0 + 70, 0, 255).astype(np.uint8)
    if kind == "noise":
        return np.clip(rgb + rng.normal(0, 18, rgb.shape), 0, 255).astype(np.uint8)
    if kind == "stain":
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.int32); hsv[..., 0] = (hsv[..., 0] + 25) % 180
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    if kind == "half_blank":
        o = rgb.copy(); o[:, : rgb.shape[1] * 2 // 3] = 240; return o
    raise ValueError(kind)


def _synth(args):
    name, kind, lap_thr, seed = args
    rng = np.random.default_rng(seed); rgb = degrade(load_image(name), kind, rng); mask = load_mask(name)
    if mask is not None and mask.shape != rgb.shape[:2]:
        mask = cv2.resize(mask.astype(np.int32), rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    if kind == "half_blank" and mask is not None:
        mask = mask.copy(); mask[:, : rgb.shape[1] * 2 // 3] = 0
    tis = tissue_mask(rgb); f = scan_feats(rgb, mask, tis, lap_thr); f.update(spec_feats(rgb, mask, tis)); f.pop("_tile_lap")
    f.update(image_filename=name, kind=kind); return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test", "final"])
    ap.add_argument("--ref_splits", nargs="+", default=["train", "val"], help="ảnh tham chiếu (coi là đạt) để đặt ngưỡng")
    ap.add_argument("--yolo", default=str(Path(__file__).resolve().parents[3] / "datn/checkpoints/yolov26_riva_ultrlytics.pt"),
                    help="checkpoint YOLO (ultralytics, 8 lớp, chỉ RIVA) -> điểm tế bào n_det + lớp dự đoán cho luật TBS; '' = bỏ")
    ap.add_argument("--det", default="", help="(thay cho --yolo) csv điểm có sẵn image_filename,x,y,det_score")
    ap.add_argument("--det_thr", type=float, default=0.25)
    ap.add_argument("--abn_thr", type=float, default=0.4, help="YOLO: hộp lớp bất thường có conf ≥ ngưỡng này -> ảnh có tế bào bất thường")
    ap.add_argument("--imgsz", type=int, default=0, help="cỡ ảnh suy luận YOLO (0 = theo lúc train)")
    ap.add_argument("--pred", default="", help="pred_*.csv trong WORK/stage4 (logit_0..7) -> luật TBS 'có bất thường -> đạt'")
    ap.add_argument("--min_nuc", type=int, default=15, help="ít hơn số nhân này / ảnh 1024² -> ít tế bào (1 trường nhìn, KHÔNG phải ngưỡng 5.000 của cả slide)")
    ap.add_argument("--min_tissue", type=float, default=0.05, help="tỉ lệ diện tích có mẫu tối thiểu")
    ap.add_argument("--no_abn_gt", action="store_true", help="không dùng nhãn GT train/val cho luật 'có bất thường -> đạt'")
    ap.add_argument("--max_obscured", type=float, default=0.75)
    ap.add_argument("--synth", type=int, default=0)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    od_ = OUT / "qc"; od_.mkdir(parents=True, exist_ok=True)

    det, yabn = {}, {}
    if a.det:
        fd = Path(a.det) if Path(a.det).is_absolute() else WORK / a.det
        dd = pd.read_csv(fd)
    elif a.yolo and Path(a.yolo).exists():
        dd = run_yolo(a.yolo, [n for s in a.splits for n in images_of(s)], a.imgsz, od_ / f"det_{Path(a.yolo).stem}.csv")
        ab = dd[dd.cls_name.isin([CLASSES[i] for i in ABN]) & (dd.det_score >= a.abn_thr)]; yabn = ab.groupby("image_filename").size().to_dict()
    else:
        dd = None; print(f"[qc] (không có detector: --yolo {a.yolo!r} không tồn tại -> bỏ n_det)", flush=True)
    if dd is not None:
        dd = dd[dd.det_score >= a.det_thr]; det = {n: g[["x", "y"]].to_numpy() for n, g in dd.groupby("image_filename")}
        print(f"[qc] detector: {len(dd)} điểm (conf ≥ {a.det_thr}) trên {len(det)} ảnh", flush=True)

    items = [(n, s, None, det.get(n)) for s in a.splits for n in images_of(s)]
    print(f"[qc] {len(items)} ảnh ({', '.join(a.splits)}) — lượt 1: đặc trưng", flush=True)
    rows = run_features(items, a.workers)
    D = pd.DataFrame(rows)
    if "error" in D and D.error.notna().any():
        print(f"[qc] lỗi {D.error.notna().sum()} ảnh, vd: {D.error.dropna().iloc[0]}", flush=True); D = D[D.error.isna()].copy()
        if D.empty:
            sys.exit("[qc] mọi ảnh đều lỗi -> dừng")
    R = D[D.split.isin(a.ref_splits)]
    lap_thr = float(np.nanpercentile(np.concatenate([t for t in R._tile_lap]), 5))
    D["blur_frac"] = [float(np.mean(t < lap_thr)) for t in D._tile_lap]; D = D.drop(columns="_tile_lap")
    st = stain_fit(D[D.split.isin(a.ref_splits)]); D["stain_dist"] = stain_dist(D, st)
    R = D[D.split.isin(a.ref_splits)]
    scan_b, spec_b = robust_bounds(R, SCAN), robust_bounds(R, SPEC)
    spec_b["n_nuc"]["lo"] = max(spec_b["n_nuc"]["lo"], a.min_nuc)          # ít nhân: ngưỡng tuyệt đối hoặc lệch xa phân bố
    spec_b["tissue_frac"]["lo"] = max(spec_b["tissue_frac"]["lo"], a.min_tissue)
    flag(D, scan_b, "scan"); flag(D, spec_b, "spec")
    over = D.obscured > a.max_obscured
    D.loc[over, "spec_reasons"] = D.loc[over, "spec_reasons"].str.cat([";obscured>0.75"] * over.sum()).str.strip(";"); D.loc[over, "spec_ok"] = False

    D["n_abn"] = 0
    if not a.no_abn_gt:                                                     # train/val: tế bào bất thường theo nhãn GT
        A = load_annotations(); na = A[A["class"].isin(ABN)].groupby("image_filename").size()
        D["n_abn"] = D.image_filename.map(na).fillna(0).astype(int)
    if yabn:                                                                # test/final: tế bào bất thường theo lớp YOLO
        D["n_abn_yolo"] = D.image_filename.map(yabn).fillna(0).astype(int)
        D["n_abn"] = np.where(D.split.isin(["train", "val"]) & (not a.no_abn_gt), D.n_abn, D.n_abn_yolo)
    if a.pred:
        P = pd.read_csv(WORK / "stage4" / f"{a.pred}.csv"); L = P[[f"logit_{c}" for c in range(len(CLASSES))]].to_numpy()
        Pr = np.exp(L - L.max(1, keepdims=True)); Pr /= Pr.sum(1, keepdims=True); P["p_abn"] = Pr[:, ABN].sum(1)
        na = P[P.p_abn >= 0.5].groupby("image_filename").size(); D["n_abn"] = np.maximum(D.n_abn, D.image_filename.map(na).fillna(0).astype(int))
    if True:
        rescue = (~D.spec_ok) & (D.n_abn > 0)
        D.loc[rescue, "spec_reasons"] += ";(có bất thường -> đạt theo TBS)"; print(f"[qc] luật TBS: {int(rescue.sum())} ảnh cờ mẫu được cứu vì có tế bào bất thường", flush=True); D.loc[rescue, "spec_ok"] = True
    D["qc_ok"] = D.scan_ok & D.spec_ok
    D["qc"] = np.where(D.qc_ok, "PASS", np.where(~D.scan_ok & ~D.spec_ok, "FAIL_both", np.where(~D.scan_ok, "FAIL_scan", "FAIL_specimen")))
    D["slide"] = D.image_filename.map(lambda n: slide_of(Path(n).stem))
    D.to_csv(od_ / "qc_image.csv", index=False, float_format="%.5f")
    json.dump(dict(lap_thr=lap_thr, Q=Q, M=M, scan=scan_b, spec=spec_b, stain=st, min_nuc=a.min_nuc, max_obscured=a.max_obscured),
              open(od_ / "qc_ref.json", "w"), indent=1, default=float)

    S = D.groupby("slide").agg(split=("split", "first"), n_img=("image_filename", "size"), n_nuc_sum=("n_nuc", "sum"), n_nuc_mean=("n_nuc", "mean"),
                               scan_pass=("scan_ok", "mean"), spec_pass=("spec_ok", "mean"), obscured_mean=("obscured", "mean")).reset_index()
    S["slide_qc"] = np.where((S.scan_pass >= 0.5) & (S.spec_pass >= 0.5), "PASS", "REVIEW")
    S.to_csv(od_ / "qc_slide.csv", index=False, float_format="%.4f")

    pd.set_option("display.width", 220)
    print("\n== ngưỡng (từ ảnh tham chiếu " + "+".join(a.ref_splits) + f", phân vị {Q}/{100 - Q}% nới {M}; ô mờ: var Lap < {lap_thr:.1f})")
    for nm, bb in (("ẢNH", scan_b), ("MẪU", spec_b)):
        print(f"   {nm}: " + " | ".join(f"{c} {'≥' + format(b['lo'], '.3g') if b['lo'] is not None else ''}{' ≤' + format(b['hi'], '.3g') if b['hi'] is not None else ''}" for c, b in bb.items()))
    print("\n== kết quả QC mỗi ảnh theo split\n" + pd.crosstab(D.split, D.qc, margins=True).to_string())
    rs = D.loc[~D.qc_ok, ["scan_reasons", "spec_reasons"]].agg(";".join, axis=1).str.split(";").explode()
    rs = rs[rs.str.len() > 0].str.replace("(có bất thường -> đạt theo TBS)", "rescue_TBS", regex=False)
    print("\n== lý do cờ (ảnh có thể nhiều lý do)\n" + rs.value_counts().to_string())
    print(f"\n== slide: {len(S)} slide, REVIEW {int((S.slide_qc == 'REVIEW').sum())}", flush=True)
    worst_montage(D, od_ / "qc_worst.png")

    if a.synth:
        synth_check(D, lap_thr, st, scan_b, spec_b, a, od_)
    if a.eval:
        eval_value(D, det, od_)
    print(f"-> {od_}/qc_image.csv, qc_slide.csv, qc_ref.json, qc_worst.png")
    print("=== DONE", flush=True)


def worst_montage(D, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    picks = [("focus_lap", True, "mờ nhất"), ("edge_nuc", True, "biên nhân kém sắc"), ("stain_dist", False, "màu lạ nhất"),
             ("n_nuc", True, "ít nhân nhất"), ("obscured", False, "bị che nhiều nhất"), ("crowd_frac", False, "chồng lấp nhất")]
    fig, ax = plt.subplots(len(picks), 5, figsize=(15, 3.2 * len(picks)))
    for r, (c, asc, t) in enumerate(picks):
        sub = D.dropna(subset=[c]).sort_values(c, ascending=asc).head(5)
        for k in range(5):
            ax[r, k].axis("off")
            if k < len(sub):
                row = sub.iloc[k]; ax[r, k].imshow(load_image(row.image_filename))
                ax[r, k].set_title(f"{t}\n{row.image_filename} {c}={row[c]:.3g}\n{row.qc}", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=70); plt.close(fig); print(f"   -> {path}", flush=True)


def synth_check(D, lap_thr, st, scan_b, spec_b, a, od_):
    kinds = ["clean", "blur1.5", "blur3", "dark", "bright", "noise", "stain", "half_blank"]
    names = D[(D.split == "val") & D.qc_ok].image_filename.sample(min(a.synth, int(((D.split == "val") & D.qc_ok).sum())), random_state=0).tolist()
    print(f"\n== kiểm chứng tổng hợp: {len(names)} ảnh val ĐẠT × {len(kinds)} kiểu hỏng", flush=True)
    with Pool(a.workers) as p:
        X = pd.DataFrame(p.map(_synth, [(n, k, lap_thr, i) for i, n in enumerate(names) for k in kinds], chunksize=2))
    X["stain_dist"] = stain_dist(X, st); flag(X, scan_b, "scan"); flag(X, spec_b, "spec")
    X.loc[X.obscured > a.max_obscured, "spec_ok"] = False
    X["co_mau_raw"] = ~X.spec_ok                                                                  # cờ mẫu TRƯỚC luật TBS (đo độ nhạy đặc trưng)
    X.loc[X.image_filename.map(D.set_index("image_filename").n_abn) > 0, "spec_ok"] = True      # cùng luật TBS như ảnh thật
    X["flagged"] = ~(X.scan_ok & X.spec_ok)
    T_ = X.groupby("kind").agg(bat_duoc=("flagged", "mean"), co_anh=("scan_ok", lambda s: 1 - s.mean()), co_mau=("spec_ok", lambda s: 1 - s.mean()), co_mau_truoc_TBS=("co_mau_raw", "mean"),
                               focus=("focus_lap", "median"), edge=("edge_nuc", "median"), stain=("stain_dist", "median")).reindex(kinds)
    T_.to_csv(od_ / "qc_synth.csv", float_format="%.4f")
    print("   (clean = tỉ lệ BÁO NHẦM; còn lại = tỉ lệ BẮT ĐƯỢC)\n" + T_.round(3).to_string(), flush=True)


def eval_value(D, det, od_):
    A = load_annotations(); A = A[A.split == "val"]; V = D[D.split == "val"]; lines = []
    if not det:
        print("[qc] --eval cần --det", flush=True); return
    from scipy.spatial import cKDTree
    rec = {}
    for n, g in A.groupby("image_filename"):
        if n in det and len(det[n]):
            d, _ = cKDTree(det[n]).query(g[["x", "y"]].to_numpy()); rec[n] = float((d <= 30).mean())
    V = V.assign(recall=V.image_filename.map(rec)).dropna(subset=["recall"])
    if V.empty:
        print("[qc] --eval: không có ảnh val có cả GT và điểm detector", flush=True); return
    lines.append(f"ảnh val có GT + điểm detector: {len(V)}")
    for k, g in V.groupby("qc"):
        lines.append(f"   {k:14s}: {len(g):4d} ảnh, recall YOLO trung bình {g.recall.mean():.3f}")
    for c in list(SCAN) + list(SPEC) + ["obscured", "n_det"]:
        if c in V and V[c].notna().sum() > 10:
            lines.append(f"   Spearman({c:11s}, recall) = {V[c].corr(V.recall, method='spearman'):+.3f}")
    txt = "\n".join(lines); open(od_ / "qc_eval.txt", "w").write(txt + "\n"); print("\n== giá trị QC cho model (val)\n" + txt, flush=True)


if __name__ == "__main__":
    main()
