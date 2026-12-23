"""TẦNG 5 · tạo file nộp, tối ưu theo mAP50-95 (bộ chấm CHÍNH THỨC riva_metrics) trên val.
1. Xác suất tầng 4: một hoặc nhiều file stage4/pred_<tên>.csv (nhiều file -> trung bình xác suất: ensemble B + C, nhiều seed, ...).
2. (tuỳ chọn) trộn với Co-DINO 8 lớp: mỗi tế bào lấy điểm cao nhất của từng lớp trong các detection Co-DINO cách <= 12 px,
   chuẩn hoá thành phân phối q; p = (1 - w) · p_tầng4 + w · q (không có detection Co-DINO gần -> giữ p_tầng4).
3. Mỗi tế bào xuất top-k nhãn (mỗi nhãn 1 dòng); conf = det_score^α · p(nhãn) · p_lab^γ
   (p_lab = 1 - p('không nhãn') của tầng 3 khi có lớp 9; γ = 0 = không dùng).
   (tuỳ chọn) --merge_px: TRƯỚC bước 3, gộp trùng KHÔNG PHÂN LỚP theo vị trí: detection điểm cao nhất giữ lại, các detection khác cách nó
   <= merge_px bị gộp vào; --merge_how mix = xác suất lớp = trung bình (trọng số det_score) cả cụm (giữ giả thuyết lớp của bản trùng),
   keep = xác suất của detection giữ lại. Chọn merge_px theo khoảng cách thật giữa tế bào (GT train: < 16 px 0.9 %, < 20 px 2.2 %).
4. Mỗi (ảnh, lớp) giữ tối đa 100 dòng conf cao nhất (bộ chấm chỉ tính 100). Toạ độ đổi về toạ độ NHÃN (+ b), float, box S x S, không cắt ở mép.
k, α, S, w quét trên val; cấu hình tốt nhất dùng để ghi file nộp cho test.

Chạy:  python src/stage3/t51_submit.py --preds C_s0 [B_s0 ...] [--codino codino8]
Kết quả: <RIVA3_OUT>/t51_submit/{sweep.csv, best.json, results_val.csv, results.csv, results_test_prelim.csv, results_final.csv}
"""
# THƯ VIỆN
import argparse
from pathlib import Path
import itertools
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from config import WORK, OUT, METRICS_DIR, FUSE_PX, MAX_DET_PER_CLASS, ANN_DIR, CLASSES, to_label, images_of

N_CLS = len(CLASSES)
warnings.filterwarnings("ignore", message="Encountered more than 100 detections")   # đã chủ động giữ 100 dòng / (ảnh, lớp)
warnings.filterwarnings("ignore", category=FutureWarning)


# Chấm mAP50-95 bằng bộ chấm chính thức.
def official_map(preds, gts):
    """mAP@[.5:.95] bằng bộ chấm chính thức (riva_metrics)."""
    for p in (METRICS_DIR.parent, METRICS_DIR):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    try:
        from riva_metrics import RIVA3C_Tester
    except ImportError:
        from metrics import RIVA3C_Tester
    res = RIVA3C_Tester.compute_mAP(preds, gts)
    return {k: float(res[k]) for k in ("map", "map_50", "map_75")}


# Đọc xác suất lớp; nhiều file thì lấy trung bình.
def load_probs(names):
    dfs = [pd.read_csv(WORK / "stage4" / f"pred_{n}.csv") for n in names]
    base = dfs[0][["node_id", "image_filename", "split", "x", "y", "det_score", "source_gt", "y_label"]].copy()
    base["plab"] = np.mean([d.plab.to_numpy() if "plab" in d else np.ones(len(d)) for d in dfs], 0)   # 1 - p('không nhãn') của tầng 3
    if any("plab2" in d for d in dfs):                                     # điểm "tế bào thật" thứ 2 (t71: ảnh xám + mask)
        base["plab2"] = np.mean([d.plab2.to_numpy() if "plab2" in d else np.ones(len(d)) for d in dfs], 0)
    P = []
    for d in dfs:
        assert (d.node_id.to_numpy() == base.node_id.to_numpy()).all(), "các file pred phải cùng thứ tự node"
        L = d[[f"logit_{c}" for c in range(N_CLS)]].to_numpy()
        e = np.exp(L - L.max(1, keepdims=True)); P.append(e / e.sum(1, keepdims=True))
    keep = ~base.source_gt.to_numpy().astype(bool)                         # bỏ GT được thêm vào (không phải detection)
    pl = [d[[f"plora_{c}" for c in range(N_CLS)]].to_numpy() for d in dfs if f"plora_0" in d]
    base["has_lora"] = bool(pl)
    PL = np.mean(pl, 0)[keep] if pl else None
    out = base[keep].reset_index(drop=True)
    out.attrs["plora"] = PL                                                # xác suất LoRA (t56) nếu file pred có
    return out, np.mean(P, 0)[keep]


# Trộn thêm xác suất từ mô hình LoRA khác (thí nghiệm).
def lora_mix(base, P, w):
    """(c2) trộn xác suất tầng 4 với xác suất UNI2-h LoRA: (1 - w) · P + w · P_LoRA."""
    PL = base.attrs.get("plora")
    if not w or PL is None:
        return P
    return (1 - w) * P + w * PL


# Lấy xác suất lớp từ Co-DINO quanh mỗi tế bào (thí nghiệm).
def codino_q(base, name):
    """(N, 8) phân phối từ Co-DINO 8 lớp quanh mỗi tế bào; hàng toàn 0 nếu không có detection gần."""
    raw = pd.read_csv(WORK / f"raw_{name}.csv")
    Q = np.zeros((len(base), N_CLS))
    by = dict(tuple(raw.groupby("image_filename")))
    for f, g in base.groupby("image_filename"):
        r = by.get(f)
        if r is None:
            continue
        tree = cKDTree(r[["x", "y"]].to_numpy()); sc = r.score.to_numpy(); cl = r["class"].to_numpy().astype(int)
        for i, nb in zip(g.index, tree.query_ball_point(g[["x", "y"]].to_numpy(), FUSE_PX)):
            for j in nb:
                Q[i, cl[j]] = max(Q[i, cl[j]], sc[j])
    s = Q.sum(1, keepdims=True)
    return np.divide(Q, s, out=np.zeros_like(Q), where=s > 0)


# BỎ TRÙNG theo lớp: hai khung cùng lớp quá gần nhau thì giữ khung điểm cao.
def dedup_class(df, px):
    """Gộp trùng trong từng (ảnh, lớp): duyệt conf giảm dần, bỏ mọi dòng CÙNG lớp cách một dòng đã giữ <= px.
    Lớp khác nhau tại cùng vị trí vẫn giữ (top-k). px = 0: không làm gì."""
    if not px or len(df) == 0:
        return df
    df = df.sort_values("conf", ascending=False, kind="stable")
    keep = np.zeros(len(df), bool); XY = df[["x", "y"]].to_numpy()
    for _, idx in df.groupby(["image_filename", "class"], sort=False).indices.items():
        xy = XY[idx]
        tree = cKDTree(xy); alive = np.ones(len(idx), bool)
        for i in range(len(idx)):                                    # idx đã theo thứ tự conf giảm dần
            if alive[i]:
                keep[idx[i]] = True
                alive[tree.query_ball_point(xy[i], px)] = False
    return df[keep]


# GỘP các điểm gần nhau thành một nhân và trộn xác suất của chúng.
def merge_groups(base, px, how="mix"):
    """Gộp trùng không phân lớp trong từng ảnh. Trả chỉ số detection giữ lại và ma trận thưa M (n_giữ, n) sao cho P_gộp = M @ P."""
    from scipy.sparse import csr_matrix
    XY, sc = base[["x", "y"]].to_numpy(), np.clip(base.det_score.to_numpy(), 1e-9, None)
    nid = base.nuc_id.to_numpy() if "nuc_id" in base else None             # t51 --merge_nuc: id nhân CellposeSAM của detection (−1 = không có)
    keep, ri, ci, vals = [], [], [], []
    for _, idx in base.groupby("image_filename", sort=False).indices.items():
        o = idx[np.argsort(-sc[idx], kind="stable")]
        tree = cKDTree(XY[o]); alive = np.ones(len(o), bool)
        for i in range(len(o)):
            if not alive[i]:
                continue
            nb = np.array([j for j in tree.query_ball_point(XY[o[i]], px) if alive[j]])
            if nid is not None and nid[o[i]] >= 0:                            # gộp có xét nhân: KHÔNG gộp detection nằm trên NHÂN KHÁC của anchor
                nb = np.array([j for j in nb if nid[o[j]] < 0 or nid[o[j]] == nid[o[i]] or j == i])
            alive[nb] = False
            mem = o[nb] if how == "mix" else o[i:i + 1]
            ri += [len(keep)] * len(mem); ci += mem.tolist(); vals += (sc[mem] / sc[mem].sum()).tolist()
            keep.append(o[i])
    return np.array(keep), csr_matrix((vals, (ri, ci)), shape=(len(keep), len(base)))


# TẠO DÒNG NỘP: mỗi nhân ghi top-k lớp, điểm = det^alpha x p^gamma, khung 100 px.
def make_rows(base, P, k, alpha, box, gamma=0.0, dedup=0.0):
    k = min(int(k), P.shape[1]); top = np.argsort(-P, 1)[:, :k]                 # topk > số lớp = lấy mọi lớp
    n = len(base)
    ii = np.repeat(np.arange(n), k); cc = top.reshape(-1)
    av = np.broadcast_to(np.asarray(alpha, float), (N_CLS,)) if np.ndim(alpha) else np.full(N_CLS, float(alpha))   # α theo lớp (--alpha_cls)
    conf = np.clip(base.det_score.to_numpy(), 1e-6, 1)[ii] ** av[cc] * P[ii, cc]
    g = np.broadcast_to(np.asarray(gamma, float), (N_CLS,)) if np.ndim(gamma) else np.full(N_CLS, float(gamma))
    if g.any() and "plab" in base:                                         # số mũ p_tế_bào theo lớp (mặc định cùng một γ)
        conf = conf * np.clip(base.plab.to_numpy(), 1e-6, 1)[ii] ** g[cc]
    lab = to_label(base[["x", "y"]].to_numpy())[ii]
    df = pd.DataFrame(dict(image_filename=base.image_filename.to_numpy()[ii], x=lab[:, 0], y=lab[:, 1], width=float(box), height=float(box),
                           conf=conf, **{"class": cc}))
    df = dedup_class(df.sort_values("conf", ascending=False, kind="stable"), dedup)
    return df.groupby(["image_filename", "class"], sort=False).head(MAX_DET_PER_CLASS).reset_index(drop=True)


# Tần suất các lớp trong tập train.
def class_prior():
    """Tần suất lớp trên GT train (cho chỉnh logit kiểu Menon et al. 2021)."""
    ann = pd.read_csv(ANN_DIR / "train.csv")
    c = np.bincount(ann["class"].astype(int), minlength=N_CLS).astype(float)
    return c / c.sum()


# Chỉnh logit: nâng điểm lớp hiếm lên theo tần suất lớp.
def adjust(P, tau=0.0, bias=0.0, bias_cls=None, prior=None):
    """Chỉnh logit SAU KHI TRAIN rồi chuẩn hoá lại: log p'(c) = log p(c) + tau · log prior(c) + bias · [c thuộc bias_cls].
    tau > 0: kéo về tần suất thật của train (hạ lớp hiếm bị đoán quá tay do sampler cân bằng); tau < 0: ngược lại.
    bias < 0 với bias_cls = [SCC]: hạ riêng SCC (lớp 'hút' HSIL / ENDO). Thứ hạng TRONG một lớp đổi vì mẫu số chuẩn hoá khác nhau giữa các tế bào."""
    if not tau and not bias:
        return P
    lg = np.log(np.clip(P, 1e-12, None))
    if tau:
        lg = lg + tau * np.log(prior)[None]
    if bias and bias_cls:
        lg[:, bias_cls] += bias
    e = np.exp(lg - lg.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


# Hiệu chỉnh riêng từng lớp.
def calibrate(P, cal):
    """Hiệu chỉnh theo lớp của t68: log p' = W ⊙ log p + b, chuẩn hoá lại. cal = None: giữ nguyên."""
    if cal is None:
        return P
    lg = np.asarray(cal["W"])[None] * np.log(np.clip(P, 1e-12, None)) + np.asarray(cal["b"])[None]
    e = np.exp(lg - lg.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


# Trộn hai nguồn xác suất 'là tế bào'.
def with_plab2(df, w):
    """p_tế_bào = plab^(1 - w) · plab2^w (t71). w = 0 hoặc không có plab2: giữ nguyên."""
    if not w or "plab2" not in df:
        return df
    df = df.copy()
    df["plab"] = np.clip(df.plab.to_numpy(), 1e-6, 1) ** (1 - w) * np.clip(df.plab2.to_numpy(), 1e-6, 1) ** w
    return df


# Số mũ gamma riêng cho từng lớp.
def gamma_vec(gm, gc, gcls):
    """γ cho từng lớp: gm cho mọi lớp, riêng các lớp gcls dùng gc (gc < 0: giữ gm)."""
    g = np.full(N_CLS, float(gm))
    if gc is not None and gc >= 0:
        g[gcls] = gc
    return g


# Gán mỗi detection cho nhân gần nhất theo mask.
def assign_nuclei(base, r):
    """Gán mỗi detection cho nhân CellposeSAM gần nhất trong r px (id toàn cục; −1 nếu không có) -> cột nuc_id cho merge_groups (--merge_nuc)."""
    nuc = pd.read_csv(WORK / "nuclei.csv", usecols=["image_filename", "cx", "cy"]); by = {f: g[["cx", "cy"]].to_numpy() for f, g in nuc.groupby("image_filename")}
    off = {f: k * 100000 for k, f in enumerate(by)}; nid = np.full(len(base), -1, np.int64); xy = base[["x", "y"]].to_numpy()
    for f, idx in base.groupby("image_filename").indices.items():
        if f in by:
            d, j = cKDTree(by[f]).query(xy[idx]); ok = d <= r; nid[idx[ok]] = off[f] + j[ok]
    out = base.copy(); out["nuc_id"] = nid
    print(f"--merge_nuc: {np.mean(nid >= 0):.1%} detection nằm trên một nhân CellposeSAM (<= {r:g} px)")
    return out


# Dời tâm khung về giữa khối nhân.
def snap_to_nuclei(base, px):
    """Dời tâm detection về TÂM KHỐI NHÂN CellposeSAM gần nhất (nhân diện tích bình thường, cách <= px). Các bản trùng của cùng một tế bào
    chụm về cùng một điểm (gộp trùng hiệu quả hơn) và tâm chính xác hơn. Toạ độ hình học (như nuclei.csv của t10)."""
    nuc = pd.read_csv(WORK / "nuclei.csv")
    rng = json.loads((WORK / "nuclei_area_range.json").read_text())
    nuc = nuc[(nuc.area >= rng["area_min"]) & (nuc.area <= rng["area_max"])]
    by = {f: g[["cx", "cy"]].to_numpy() for f, g in nuc.groupby("image_filename")}
    xy = base[["x", "y"]].to_numpy().copy(); moved = 0
    for f, idx in base.groupby("image_filename").indices.items():
        if f not in by:
            continue
        d, j = cKDTree(by[f]).query(xy[idx])
        ok = d <= px
        xy[idx[ok]] = by[f][j[ok]]; moved += int(ok.sum())
    out = base.copy(); out["x"], out["y"] = xy[:, 0], xy[:, 1]
    print(f"--snap_px {px:g}: dời {moved} / {len(base)} detection ({moved / max(1, len(base)):.0%}) về tâm khối nhân")
    return out


# Trộn hai nguồn xác suất.
def mix(P, Q, w):
    if Q is None or w == 0:
        return P
    has = Q.sum(1) > 0
    out = P.copy(); out[has] = (1 - w) * P[has] + w * Q[has]
    return out


# CHƯƠNG TRÌNH CHÍNH: thử tham số trên val rồi áp dụng cho tập test/final.
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=True, help="tên trong stage4/pred_<tên>.csv (nhiều tên = ensemble)")
    ap.add_argument("--codino", default="", help="tên raw_<tên>.csv của Co-DINO 8 lớp (có cột class)")
    ap.add_argument("--topk", type=int, nargs="+", default=[1, 2, 3]); ap.add_argument("--alpha", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--box", type=float, nargs="+", default=[96, 100, 104]); ap.add_argument("--w", type=float, nargs="+", default=[0.0, 0.25, 0.5])
    ap.add_argument("--lora_w", type=float, nargs="+", default=[0.0], help="(c2) trọng số trộn xác suất UNI2-h LoRA (cần pred có cột plora_*)")
    ap.add_argument("--dedup", type=float, nargs="+", default=[0.0], help="bán kính gộp trùng cùng lớp (px), ví dụ 0 6 8 10 12")
    ap.add_argument("--merge_px", type=float, nargs="+", default=[0.0], help="gộp trùng không phân lớp (px), ví dụ 0 12 16; 0 = tắt")
    ap.add_argument("--merge_how", choices=["mix", "keep"], default="mix", help="mix: trộn xác suất cả cụm; keep: giữ xác suất detection điểm cao nhất")
    ap.add_argument("--gamma", type=float, nargs="+", default=[0.0], help="số mũ của p_lab; ví dụ 0 0.5 1 2 khi tầng 3 có lớp 'không nhãn'")
    ap.add_argument("--la_tau", type=float, nargs="+", default=[0.0], help="chỉnh logit theo tần suất lớp train (Menon 2021), ví dụ 0 0.25 0.5 1")
    ap.add_argument("--bias_cls", nargs="*", default=["SCC"], help="lớp được cộng --bias vào logit")
    ap.add_argument("--bias", type=float, nargs="+", default=[0.0], help="độ lệch logit cho --bias_cls, ví dụ 0 -0.25 -0.5 -1")
    ap.add_argument("--gamma_cls", nargs="*", default=["SCC"], help="lớp dùng số mũ p_tế_bào riêng --gamma_c")
    ap.add_argument("--gamma_c", type=float, nargs="+", default=[-1.0], help="γ riêng cho --gamma_cls (−1 = như --gamma), ví dụ -1 0.5 0.25 0")
    ap.add_argument("--plab2_w", type=float, nargs="+", default=[0.0], help="trọng số điểm tế bào thật thứ 2 (cột plab2 của t71), ví dụ 0 0.25 0.5 1")
    ap.add_argument("--gamma_spec", nargs="*", default=[], help="γ riêng theo lớp dạng LỚP:γ, ghi đè --gamma / --gamma_cls, ví dụ HSIL:2.5 ENDO:1.5 INFL:0.5")
    ap.add_argument("--alpha_cls", nargs="*", default=[], help="số mũ det riêng theo lớp, dạng LỚP:α, ví dụ ENDO:0.5 SCC:0.5")
    ap.add_argument("--merge_nuc", type=float, default=0.0, help="gộp có xét nhân: không gộp 2 detection nằm trên 2 nhân CellposeSAM khác nhau (gán nhân trong r px), ví dụ 6; 0 = tắt")
    ap.add_argument("--snap_px", type=float, default=0.0, help="dời tâm detection về tâm khối nhân CellposeSAM nếu cách <= snap_px (0 = tắt), ví dụ 8")
    ap.add_argument("--calib_file", default="", help="json của t68 (tham số hiệu chỉnh theo lớp)")
    ap.add_argument("--calib", nargs="+", default=["none"], help="biến thể trong --calib_file: none la1 prior tb vector")
    ap.add_argument("--out", default="t51_submit", help="thư mục ra trong <RIVA3_OUT>; đổi khi chạy song song nhiều t51")
    a = ap.parse_args()
    cals = json.loads(Path(a.calib_file).read_text()) if a.calib_file else {}
    cal_of = lambda k: None if k == "none" else cals[k]
    prior = class_prior(); bcls = [CLASSES.index(c) for c in a.bias_cls]
    if any(a.la_tau) or any(a.bias):
        print("tần suất lớp train:", dict(zip(CLASSES, prior.round(3))), "| bias cho:", a.bias_cls)
    base, P = load_probs(a.preds)
    if a.snap_px:
        base = snap_to_nuclei(base, a.snap_px)
    if a.merge_nuc:
        base = assign_nuclei(base, a.merge_nuc)
    Q = codino_q(base, a.codino) if a.codino else None
    ws = a.w if Q is not None else [0.0]
    val = base.split.to_numpy() == "val"
    gts = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]
    gts = gts[gts.image_filename.isin(set(base.image_filename[val]))]
    rows = []
    if any(a.lora_w) and base.attrs.get("plora") is None:
        print("CẢNH BÁO: file pred không có cột plora_* -> bỏ qua --lora_w")
    bv = base[val].reset_index(drop=True)
    groups = {m: merge_groups(bv, m, a.merge_how) for m in a.merge_px if m}
    gcls = [CLASSES.index(c) for c in a.gamma_cls]; gname = "+".join(a.gamma_cls)
    acls = {CLASSES.index(t.split(":")[0]): float(t.split(":")[1]) for t in a.alpha_cls}

    def avec(al):                                                             # --alpha_cls LỚP:α -> số mũ det riêng cho lớp đó, lớp khác dùng α chung
        v = np.full(N_CLS, float(al))
        for c, x in acls.items():
            v[c] = x
        return v
    if acls:
        print("α riêng theo lớp:", {CLASSES[c]: x for c, x in acls.items()})
    gsp = {CLASSES.index(t.split(":")[0]): float(t.split(":")[1]) for t in a.gamma_spec}

    def gspec(v):                                                             # --gamma_spec LỚP:γ -> ghi đè γ từng lớp (sau gamma / gamma_cls)
        v = np.array(v, float).copy()
        for c, x in gsp.items():
            v[c] = x
        return v
    if gsp:
        print("γ riêng theo lớp (gamma_spec):", {CLASSES[c]: x for c, x in gsp.items()})
    for k, al, bx, w, gm, dd, lw, mp, tau, bs, cb, pw, gc in itertools.product(a.topk, a.alpha, a.box, ws, a.gamma, a.dedup, a.lora_w, a.merge_px, a.la_tau, a.bias, a.calib, a.plab2_w, a.gamma_c):
        t0 = time.time()
        Pv = adjust(calibrate(lora_mix(base, mix(P, Q, w), lw)[val], cal_of(cb)), tau, bs, bcls, prior)
        bvw = with_plab2(bv, pw)
        bb, Pv = (bvw.iloc[groups[mp][0]].reset_index(drop=True), groups[mp][1] @ Pv) if mp else (bvw, Pv)
        df = make_rows(bb, Pv, k, avec(al), bx, gspec(gamma_vec(gm, gc, gcls)), dd)
        r = official_map(df, gts)
        rows.append(dict(topk=k, alpha=al, box=bx, w=w, gamma=gm, dedup=dd, lora_w=lw, merge_px=mp, la_tau=tau, bias=bs, calib=cb, plab2_w=pw, gamma_c=gc, n_rows=len(df), **r))
        print(f"top-{k} α={al} S={bx} w={w} γ={gm} dedup={dd} lora_w={lw} merge={mp} τ={tau} bias={bs} calib={cb} plab2_w={pw} γ_{gname}={gc}: mAP {r['map']:.4f} | mAP50 {r['map_50']:.4f} | mAP75 {r['map_75']:.4f} ({time.time() - t0:.0f}s)")
    sw = pd.DataFrame(rows).sort_values("map", ascending=False)
    d = OUT / a.out; d.mkdir(parents=True, exist_ok=True)
    sw.to_csv(d / "sweep.csv", index=False)
    b = sw.iloc[0]
    best = dict(preds=a.preds, codino=a.codino, topk=int(b.topk), alpha=float(b.alpha), box=float(b.box), w=float(b.w), gamma=float(b.gamma), dedup=float(b.dedup), lora_w=float(b.lora_w),
                merge_px=float(b.merge_px), merge_how=a.merge_how, la_tau=float(b.la_tau), bias=float(b.bias), bias_cls=a.bias_cls, calib=str(b.calib), plab2_w=float(b.plab2_w), gamma_c=float(b.gamma_c), gamma_cls=a.gamma_cls, val_map=float(b["map"]))
    (d / "best.json").write_text(json.dumps(best, indent=1))
    print("-> tốt nhất:", best)
    Pm = adjust(calibrate(lora_mix(base, mix(P, Q, best["w"]), best["lora_w"]), cal_of(best["calib"])), best["la_tau"], best["bias"], bcls, prior)

    base = with_plab2(base, best["plab2_w"])

    def merged(sel):
        bs, Ps = base[sel].reset_index(drop=True), Pm[sel]
        if not best["merge_px"]:
            return bs, Ps
        keep, M = merge_groups(bs, best["merge_px"], a.merge_how)
        return bs.iloc[keep].reset_index(drop=True), M @ Ps
    gbest = gspec(gamma_vec(best["gamma"], best["gamma_c"], gcls))
    make_rows(*merged(val), best["topk"], avec(best["alpha"]), best["box"], gbest, best["dedup"]).to_csv(d / "results_val.csv", index=False)
    te = base.split.to_numpy() == "test"
    if te.any():
        res = make_rows(*merged(te), best["topk"], avec(best["alpha"]), best["box"], gbest, best["dedup"])
        res.insert(0, "id", np.arange(len(res)))                        # trang nộp bài yêu cầu cột id
        res.to_csv(d / "results.csv", index=False)
        for tag, split in (("test_prelim", "test"), ("final", "final")):
            names = set(images_of(split))
            sub = res[res.image_filename.isin(names)].drop(columns="id")
            sub.insert(0, "id", np.arange(len(sub)))
            if len(sub):
                sub.to_csv(d / f"results_{tag}.csv", index=False)
                print(f"   {tag}: {sub.image_filename.nunique()} ảnh, {len(sub)} dòng -> results_{tag}.csv")
    print("->", d)
