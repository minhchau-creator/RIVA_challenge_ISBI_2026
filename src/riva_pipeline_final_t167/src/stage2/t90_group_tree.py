"""HEAD PHÂN CẤP BẰNG CÂY trên nền v5 (ms_bg). Chỉ dữ liệu RIVA, không GPU. Dùng lại dữ liệu đã dump của t76 (<WORK>/t76/<save>/: keepers.csv, z_train.npy, z_eval_f*.npy, morph.npy, members.csv).
Ý tưởng: TẦNG 1 chia nhóm THẤP {NILM, INFL, ASCUS, LSIL} / CAO {ENDO, HSIL, ASCH, SCC}; TẦNG 2 mỗi nhóm một cây chuyên phân lớp trong nhóm.
  p(c) = (1 − p_nền) · p(nhóm) · p(c | nhóm)        p_nền giữ nguyên v5 -> thứ hạng tế bào/nền không đổi, chỉ tên lớp đổi.
Đặc trưng (--feat): v5 = log p chung 9 lớp + logit p(cao) | z = PCA 64 của z UNI2-h+LoRA | A = ngữ cảnh ảnh, crop KHÔNG thấy (diện tích nhân / trung vị nhân cả ảnh,
  log trung vị nhân ảnh, số nhân trong 50 / 100 px, số nút trong 100 px) | B = hình thái nhân trong crop (morph.npy: log diện tích, độ tròn, solidity, eccentricity, chu vi, khoảng cách tâm) | nb = xác suất v5 của láng giềng theo vành (như t76 --rings).
Cấu hình (--cfg):
  flat_all    : 1 cây 8 lớp, không chia nhóm (mốc: chia nhóm có cần không)
  G5_all      : nhóm từ v5 (mềm) + cây trong nhóm [v5 z A B]
  G5_A        : nhóm từ v5 (mềm) + cây trong nhóm [v5 A]            (chỉ ngữ cảnh ảnh, không z/hình thái)
  G5_all_hard : nhóm từ v5 chia CỨNG (argmax) + cây [v5 z A B]      (để chứng minh mềm tốt hơn)
  GX_all      : nhóm do CÂY nhị phân [v5 z A B] + cây trong nhóm [v5 z A B]
  GX_nb       : nhóm do CÂY nhị phân [v5 z A B nb] (láng giềng thay vai GNN) + cây trong nhóm [v5 z A B]
Học: chỉ trên nút train CÓ NHÃN (đầu vào OOF: logit MS_bg_oofall + z_train, model fold không thấy ảnh đó). Cây nhóm học trên mọi nút có nhãn; cây trong nhóm chỉ học nút nhãn thuộc nhóm.
CV: 5 fold theo slide trên train (fold có sẵn trong keepers). Val: cây học trên toàn train, áp RIÊNG cho từng model v5 fold f (logit MS_bg_f{f} + z_eval_f{f}), rồi trung bình p 5 fold.
Chấm: mAP chỉ trên nút, không τ (như t76 fold_map) + accuracy 8 lớp / accuracy nhóm trên nút có nhãn val. ĐIỀU KIỆN: CV và val cùng tăng; rồi t51 τ=1 merge16 >= 0.2006 + 0.005.
Chạy:  python -u src/stage2/t90_group_tree.py                                   (mọi cấu hình, HGB của sklearn)
       python -u src/stage2/t90_group_tree.py --engine xgb                      (nếu đã cài xgboost)
       python -u src/stage2/t90_group_tree.py --cfg G5_all GX_all --write        (ghi stage4/pred_MS_bg_t90_<cfg>.csv cho t51)
       python -u src/stage2/t90_group_tree.py --cfg flat_allR --cw_pow 0.5 --suffix _cw05 --write
Thêm (2026-11-10): R = z và log p v5 trừ trung bình của ẢNH; I = thành phần lớp v5 của cả ảnh. Cấu hình flat_allR / flat_allI / flat_allRI.
Kết quả: <RIVA3_OUT>/t90_group_tree/results.csv
"""
# THƯ VIỆN (head cây của bản v6; bản cuối chỉ mượn ctx_feats và image_rel)
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier as HGB

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, SEED, N_FOLDS, CLASSES, ANN_DIR   # noqa: E402
from t76_gnn_context import joint_logp, aligned, softmax, ring_hist, fit_pca, apply_pca, root, BG   # noqa: E402
from t74_gnn_dedup import fold_map   # noqa: E402

RES = OUT / "t90_group_tree"
LOW, HIGH = [CLASSES.index(c) for c in ("NILM", "INFL", "ASCUS", "LSIL")], [CLASSES.index(c) for c in ("ENDO", "HSIL", "ASCH", "SCC")]
GROUP_OF = np.zeros(len(CLASSES), int); GROUP_OF[HIGH] = 1
CFG = {"flat_allRP": ("flat", None, ["v5", "z", "A", "B", "R", "P"]), "flat_allRF": ("flat", None, ["v5", "z", "A", "B", "R", "F"]), "flat_allRE": ("flat", None, ["v5", "z", "A", "B", "R", "E"]), "flat_allRKr": ("flat", None, ["v5", "z", "A", "B", "R", "Kr"]), "flat_allRKKr": ("flat", None, ["v5", "z", "A", "B", "R", "K", "Kr"]), "flat_allRK": ("flat", None, ["v5", "z", "A", "B", "R", "K"]), "flat_allRKi": ("flat", None, ["v5", "z", "A", "B", "R", "Ki"]), "flat_allRT": ("flat", None, ["v5", "z", "A", "B", "R", "T"]), "flat_allRTc": ("flat", None, ["v5", "z", "A", "B", "R", "Tc"]), "flat_allL": ("flat", None, ["v5", "z", "A", "B", "L"]), "flat_allRL": ("flat", None, ["v5", "z", "A", "B", "R", "L"]), "flat_allRC": ("flat", None, ["v5", "z", "A", "B", "R", "C"]), "flat_allR_pair": ("flat", None, ["v5", "z", "A", "B", "R"]),
       "flat_allRC_pair": ("flat", None, ["v5", "z", "A", "B", "R", "C"]), "flat_allRD": ("flat", None, ["v5", "z", "A", "B", "R", "D"]), "flat_allR": ("flat", None, ["v5", "z", "A", "B", "R"]), "flat_allRU": ("flat", None, ["v5", "z", "A", "B", "R", "U"]), "flat_allI": ("flat", None, ["v5", "z", "A", "B", "I"]), "flat_allRI": ("flat", None, ["v5", "z", "A", "B", "R", "I"]),
       "flat_v5": ("flat", None, ["v5"]), "flat_vz": ("flat", None, ["v5", "z"]), "flat_vzA": ("flat", None, ["v5", "z", "A"]), "flat_vzR": ("flat", None, ["v5", "z", "R"]), "flat_vzAR": ("flat", None, ["v5", "z", "A", "R"]), "flat_all": ("flat", None, ["v5", "z", "A", "B"]),"G5_all": ("v5", None, ["v5", "z", "A", "B"]), "G5_A": ("v5", None, ["v5", "A"]),
       "G5_all_hard": ("hard", None, ["v5", "z", "A", "B"]), "GX_all": ("tree", ["v5", "z", "A", "B"], ["v5", "z", "A", "B"]), "GX_nb": ("tree", ["v5", "z", "A", "B", "nb"], ["v5", "z", "A", "B"])}


OBJ_FEATS = ["O", "pc", "A", "B", "R"]                                     # head "được gán nhãn" (#18); O phải đứng ĐẦU (ràng buộc đơn điệu cột 0, 1). Không dùng CONCH (lệch trên test)
PAIRS = {c: [(CLASSES.index(x), CLASSES.index(y)) for x, y in (("NILM", "INFL"), ("LSIL", "INFL"), ("HSIL", "SCC"), ("ENDO", "HSIL"))] for c in ("flat_allR_pair", "flat_allRC_pair")}
# v7 #4 mở rộng: head cặp cho 4 cặp nhầm nhiều nhất của v6 (NILM->INFL 222, LSIL->INFL 176, HSIL->SCC 83, ENDO->HSIL 41). Mỗi cặp 1 cây nhị phân chỉ học trên tế bào của 2 lớp;
# lúc dùng giữ nguyên tổng p(a) + p(b) của cây 8 lớp, chỉ chia lại giữa a và b -> các lớp khác không đổi.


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


# Đặc trưng độ đậm của nhân.
def dark_feats(K, cache):
    """Loại D (ý tưởng v7 #1): độ đậm nhân. Nhân = instance mask CellposeSAM tại điểm (hoặc gần nhất <= 10 px, như t93). OD = −ln((I + 1) / 256).
    [OD tuyệt đối, OD / trung vị OD mọi nhân của ảnh, sắc xanh (OD đỏ − OD lam) tuyệt đối, sắc xanh − trung vị ảnh]; NaN nếu không có mask. Lưu cache."""
    if cache.exists():
        return np.load(cache)
    from config import load_image, load_mask
    from t93_endo_mask import instance_at
    from tqdm import tqdm
    out = np.full((len(K), 4), np.nan, np.float32); XY = K[["x", "y"]].to_numpy(float)
    for f, idx in tqdm(K.groupby("image_filename", sort=False).indices.items(), desc="độ đậm nhân", mininterval=20):
        m = load_mask(f)
        if m is None:
            continue
        od = -np.log((load_image(f).astype(np.float32) + 1) / 256); n = int(m.max()) + 1; cnt = np.bincount(m.ravel(), minlength=n); ok = cnt > 0; ok[0] = False
        if not ok.any():
            continue
        odm = np.bincount(m.ravel(), od.mean(2).ravel(), minlength=n) / np.maximum(cnt, 1); bl = np.bincount(m.ravel(), (od[..., 0] - od[..., 2]).ravel(), minlength=n) / np.maximum(cnt, 1)
        mo, mb = np.median(odm[ok]), np.median(bl[ok]); ids = np.array([instance_at(m, x, y) for x, y in XY[idx]]); h = ids > 0
        out[idx[h]] = np.c_[odm[ids[h]], odm[ids[h]] / mo, bl[ids[h]], bl[ids[h]] - mb]
    np.save(cache, out)
    return out


# Đặc trưng tách ENDO.
def endo_feats(K, cache):
    """v7 #19 nhóm E — dấu hiệu y văn tách ENDO khỏi SCC / HSIL, đo từ ảnh + mask nhân (không phân đoạn bào tương):
    0 màu cam (R−B)/(R+G+B) vành 2–15 px quanh nhân (sừng hoá) · 1 độ sáng vành đó · 2 số nhân sát trong 4 bán kính (chen chúc) ·
    3 đa hình cỡ nhân trong cụm (std log diện tích) · 4 lệch cỡ so hàng xóm · 5 độ đậm nhân / trung vị ảnh · 6–8 = cột 0, 1, 2 TRỪ trung vị của ẢNH.
    NaN nếu không ghép được nhân. Lưu cache."""
    if cache.exists():
        return np.load(cache)
    import cv2
    from config import load_image, load_mask
    from t93_endo_mask import instance_at
    from tqdm import tqdm
    out = np.full((len(K), 9), np.nan, np.float32); XY = K[["x", "y"]].to_numpy(float)
    for f, idx in tqdm(K.groupby("image_filename", sort=False).indices.items(), desc="đặc trưng ENDO/SCC", mininterval=20):
        m = load_mask(f)
        if m is None or m.max() == 0:
            continue
        img = load_image(f).astype(np.float32); H, W = m.shape; n = int(m.max()) + 1; cnt = np.bincount(m.ravel(), minlength=n); ok = cnt > 0; ok[0] = False
        od = np.bincount(m.ravel(), (-np.log((img + 1) / 256)).mean(2).ravel(), minlength=n) / np.maximum(cnt, 1); med_od = np.median(od[ok])
        ids = np.flatnonzero(ok); ar = cnt[ids].astype(float); la = np.log(ar)
        cy = np.bincount(m.ravel(), np.repeat(np.arange(H), W), minlength=n)[ids] / ar; cx = np.bincount(m.ravel(), np.tile(np.arange(W), H), minlength=n)[ids] / ar
        tree = cKDTree(np.c_[cx, cy]); pos = {int(i): k for k, i in enumerate(ids)}
        for t, (x, y) in zip(idx, XY[idx]):
            i = instance_at(m, x, y)
            if i == 0:
                continue
            k = pos[i]; rad = np.sqrt(ar[k] / np.pi); nb = [j for j in tree.query_ball_point([cx[k], cy[k]], 4 * rad) if j != k]
            x0, x1, y0, y1 = int(max(cx[k] - 45, 0)), int(min(cx[k] + 45, W)), int(max(cy[k] - 45, 0)), int(min(cy[k] + 45, H))
            mm = m[y0:y1, x0:x1]; dist = cv2.distanceTransform((mm != i).astype(np.uint8), cv2.DIST_L2, 3); ring = (mm == 0) & (dist > 2) & (dist <= 15)
            if ring.sum() >= 20:
                c = img[y0:y1, x0:x1][ring]; out[t, 0] = np.mean((c[:, 0] - c[:, 2]) / (c.sum(1) + 1)); out[t, 1] = c.mean() / 255
            out[t, 2] = len(nb); out[t, 5] = od[i] / med_od
            if nb:
                out[t, 3] = np.std(la[nb + [k]]); out[t, 4] = abs(la[k] - la[nb].mean())
        for j, c in ((6, 0), (7, 1), (8, 2)):
            v = out[idx, c]
            if np.isfinite(v).any():
                out[idx, j] = v - np.nanmedian(v)
    np.save(cache, out)
    return out


# Đặc trưng tách NILM / INFL / LSIL.
def tex_feats(K, cache):
    """v7 #21 nhóm F — dấu hiệu tách NILM / INFL / LSIL đo từ ảnh + mask nhân (t101: trong cùng slide độ hạt chromatin NILM/INFL .66, lồi lõm viền INFL/LSIL .63):
    0 độ hạt chromatin = std / mean độ xám trong nhân · 1 cột 0 TRỪ trung vị của ảnh · 2 lồi lõm viền nhân = 1 − diện tích / bao lồi · 3 độ thuôn (trục dài / ngắn ellipse) ·
    4 cột 2 trừ trung vị ảnh. NaN nếu không ghép được nhân. Lưu cache."""
    if cache.exists():
        return np.load(cache)
    import cv2
    from config import load_image, load_mask
    from t93_endo_mask import instance_at
    from tqdm import tqdm
    out = np.full((len(K), 5), np.nan, np.float32); XY = K[["x", "y"]].to_numpy(float)
    for f, idx in tqdm(K.groupby("image_filename", sort=False).indices.items(), desc="đặc trưng chromatin / viền", mininterval=20):
        m = load_mask(f)
        if m is None or m.max() == 0:
            continue
        g = load_image(f).astype(np.float32).mean(2); n = int(m.max()) + 1; cnt = np.bincount(m.ravel(), minlength=n).astype(float); ok = cnt > 0; ok[0] = False
        s1 = np.bincount(m.ravel(), g.ravel(), minlength=n); s2 = np.bincount(m.ravel(), (g * g).ravel(), minlength=n)
        mu = s1 / np.maximum(cnt, 1); tex = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1) - mu ** 2, 0)) / (mu + 1); med_tex = np.median(tex[ok]); H, W = m.shape
        for t, (x, y) in zip(idx, XY[idx]):
            i = instance_at(m, x, y)
            if i == 0 or cnt[i] < 10:
                continue
            out[t, 0] = tex[i]; out[t, 1] = tex[i] - med_tex
            x0, x1, y0, y1 = int(max(x - 50, 0)), int(min(x + 50, W)), int(max(y - 50, 0)), int(min(y + 50, H))
            cs, _ = cv2.findContours((m[y0:y1, x0:x1] == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cs:
                cc = max(cs, key=cv2.contourArea); out[t, 2] = 1 - cv2.contourArea(cc) / max(cv2.contourArea(cv2.convexHull(cc)), 1)
                if len(cc) >= 5:
                    (_, _), (a1, a2), _ = cv2.fitEllipse(cc); out[t, 3] = max(a1, a2) / max(min(a1, a2), 1e-3)
        v = out[idx, 2]
        if np.isfinite(v).any():
            out[idx, 4] = v - np.nanmedian(v)
    np.save(cache, out)
    return out


# Kiểm tra UNI2-h đã 'thấy' độ đậm chưa.
def probe(Zp, R, Dk, fold):
    """UNI2-h đã 'thấy' độ đậm chưa? Ridge đoán từng cột D từ PCA64(z) (và từ R), CV theo fold. R² ~ 0: z không chứa; R² cao: z đã mã hoá (chưa chắc đã dùng để phân loại)."""
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    names = ["OD tuyệt đối", "OD / trung vị ảnh", "sắc xanh tuyệt đối", "sắc xanh − trung vị ảnh"]
    for j, nm in enumerate(names):
        ok = ~np.isnan(Dk[:, j]); r = {}
        for tag, X in (("z", Zp), ("R", R[:, :Zp.shape[1]])):
            pr = np.zeros(ok.sum())
            for g in np.unique(fold):
                tr, te = (fold[ok] != g), (fold[ok] == g); pr[te] = Ridge(alpha=10.0).fit(X[ok][tr], Dk[ok, j][tr]).predict(X[ok][te])
            r[tag] = r2_score(Dk[ok, j], pr)
        print(f"   probe {nm:26s}: R² từ PCA64(z) {r['z']:.3f} | từ R (z − mặt bằng ảnh) {r['R']:.3f}", flush=True)


# Đặc trưng vành.
def rings_of(K, B):
    out = np.zeros((len(K), ring_hist(np.zeros((2, 2)), B[:2]).shape[1]), np.float32); XY = K[["x", "y"]].to_numpy(np.float32)
    for _, idx in K.groupby("image_filename", sort=False).indices.items():
        out[idx] = ring_hist(XY[idx], B[idx])
    return out


# Đặc trưng từ xác suất v5.
def v5_feats(B):
    P = softmax(B); cell = np.clip(P[:, :BG].sum(1), 1e-8, None); ph = np.clip(P[:, HIGH].sum(1) / cell, 1e-6, 1 - 1e-6)
    return np.c_[np.clip(B, -12, 0), np.log(ph) - np.log1p(-ph)].astype(np.float32), ph


SEV = np.array([{"NILM": 0.0, "ENDO": 0.0, "INFL": 0.5, "ASCUS": 1.0, "LSIL": 2.0, "ASCH": 3.0, "HSIL": 4.0, "SCC": 5.0}[c] for c in CLASSES])   # thang Bethesda (trục vảy)
TRIADS = [("ASCH", "HSIL", "INFL"), ("ASCUS", "LSIL", "INFL"), ("HSIL", "SCC", "ASCH"), ("ASCUS", "NILM", "LSIL")]


# Độ mâu thuẫn giữa các lớp gần nhau.
def dir_feats(B):
    """Nhóm U (v9 #2, kiểu DUC): độ MÂU THUẪN từ xác suất v5. Mỗi bộ 3 lớp láng giềng: m = tổng p, H3 = entropy chuẩn hoá trong 3 lớp (≈ U_data);
    + entropy 8 lớp, top1 − top2, vị trí trên thang Bethesda E[s] và độ trải Std[s]. 4·2 + 4 = 12 cột."""
    P = softmax(B)[:, :BG]; P = P / np.clip(P.sum(1, keepdims=True), 1e-8, None); out = []
    for t in TRIADS:
        S3 = P[:, [CLASSES.index(c) for c in t]]; m = S3.sum(1); Q = S3 / np.clip(m[:, None], 1e-12, None)
        out += [m, -(Q * np.log(np.clip(Q, 1e-12, 1))).sum(1) / np.log(3)]
    s2 = -np.sort(-P, 1); mu = P @ SEV; sd = np.sqrt(np.clip(P @ SEV ** 2 - mu ** 2, 0, None))
    out += [-(P * np.log(np.clip(P, 1e-12, 1))).sum(1) / np.log(BG), s2[:, 0] - s2[:, 1], mu, sd]
    return np.stack(out, 1).astype(np.float32)


# Cây xuất bằng chứng (thí nghiệm).
class EDLBoost:
    """v9 #3: cây boosting xuất EVIDENCE (Dirichlet), không xuất softmax. α_c = exp(f_c) + 1, p = α / Σα (kỳ vọng Dirichlet).
    Loss (Sensoy 2018, rủi ro Bayes của CE): Σ_c y_c (ψ(S) − ψ(α_c)) + λ Σ_c (1 − y_c) e_c (phạt evidence lớp sai). XGBoost + objective tự viết (grad / hess chéo)."""

    def __init__(self, a, k):
        self.a, self.k = a, k

    def fit(self, X, y, sample_weight=None):
        import xgboost as xgb
        from scipy.special import polygamma
        K, n, a = self.k, len(y), self.a; Y = np.eye(K)[y]; w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float); w = (w / w.mean())[:, None]

        def obj(pred, _d):
            F = np.clip(np.asarray(pred, np.float64).reshape(n, K), -10, 10); e = np.exp(F); A = e + 1; S = A.sum(1, keepdims=True)
            dA = polygamma(1, S) - Y * polygamma(1, A) + a.edl_lam * (1 - Y)                 # ∂L/∂α_c
            g = dA * e; h = (polygamma(2, S) - Y * polygamma(2, A)) * e * e + dA * e        # ∂L/∂f_c, ∂²L/∂f_c² (chéo)
            return (w * g).reshape(np.shape(pred)), (w * np.maximum(np.abs(h), 1e-4)).reshape(np.shape(pred))
        prm = dict(num_class=K, max_depth=a.depth, eta=a.lr, subsample=0.8, colsample_bytree=0.5, reg_lambda=1.0, min_child_weight=a.leaf / 4, tree_method="hist",
                   seed=SEED + getattr(a, "seed_i", 0), nthread=8, disable_default_eval_metric=1, base_score=0.0)
        self.bst = xgb.train(prm, xgb.DMatrix(X), num_boost_round=a.iters, obj=obj); self.classes_ = np.arange(K)
        return self

    def alpha(self, X):
        import xgboost as xgb
        F = np.asarray(self.bst.predict(xgb.DMatrix(X), output_margin=True)).reshape(len(X), self.k)
        return np.exp(np.clip(F, -10, 10)) + 1

    def predict_proba(self, X):
        A = self.alpha(X); return A / A.sum(1, keepdims=True)


BTW_NB = {"ASCUS": ("LSIL", "INFL"), "ASCH": ("HSIL", "INFL"), "HSIL": ("ASCH", "SCC"), "LSIL": ("ASCUS", "INFL"), "SCC": ("HSIL", "ASCH"), "ENDO": ("NILM", "HSIL"), "INFL": ("NILM", "LSIL"), "NILM": ("INFL", "ENDO")}


# Chỉnh điểm các trường hợp lưng chừng.
def btw_apply(Pj, spec):
    """Điểm 'lưng chừng' (an_between_score) áp lên xác suất chung 9 lớp. spec = 'LỚP:kiểu:w' nối bằng '+', kiểu geo | add | ud.
    Đổi cột p(c | tế bào) của lớp đó, co giãn giữ trung bình, chuẩn hoá lại 8 lớp; p_tb giữ nguyên."""
    cell = np.clip(Pj[:, :BG].sum(1), 1e-12, None); P = Pj[:, :BG] / cell[:, None]; Q = P.copy()
    for sp in spec.split("+"):
        c, kind, w = sp.split(":"); w = float(w); i = CLASSES.index(c); ia, ib = (CLASSES.index(x) for x in BTW_NB[c]); pc = P[:, i]; mid = np.sqrt(P[:, ia] * P[:, ib])
        if kind == "geo":
            sc = np.clip(pc, 1e-12, None) ** (1 - w) * np.clip(mid, 1e-12, None) ** w
        elif kind == "add":
            sc = pc + w * mid
        else:
            S3 = P[:, [i, ia, ib]]; m = S3.sum(1); q = S3 / np.clip(m[:, None], 1e-12, None); sc = pc + w * m * (-(q * np.log(np.clip(q, 1e-12, 1))).sum(1) / np.log(3))
        Q[:, i] = sc * pc.mean() / max(sc.mean(), 1e-12)
    Q /= Q.sum(1, keepdims=True); out = Pj.copy(); out[:, :BG] = Q * cell[:, None]
    return out


# Tách xác suất lớp và xác suất là tế bào.
def _cond(Pj):
    cell = np.clip(Pj[:, :BG].sum(1), 1e-12, None); return Pj[:, :BG] / cell[:, None], cell


# Ghép lại hai phần.
def _rebuild(Pj, Q, cell):
    out = Pj.copy(); out[:, :BG] = Q / Q.sum(1, keepdims=True) * cell[:, None]; return out


# Nhóm chỉ số theo ảnh.
def _groups(names):
    return pd.Series(np.arange(len(names))).groupby(np.asarray(names)).indices


# Ước lượng tỉ lệ lớp của từng ảnh rồi chỉnh theo.
def em_refine(Pj, names, pi0, lam, iters=30):
    """v9 refine bước 0: EM prior adaptation theo TỪNG ẢNH (Saerens 2002). Ước lượng tỉ lệ lớp π_ảnh từ p (trọng số p_tb),
    rồi p'(c|x) ∝ p(c|x)·(π_ảnh(c)/π0(c))^λ  (λ = hệ số co: 0 = không chỉnh, 1 = EM đầy đủ)."""
    P, cell = _cond(Pj); Q = P.copy()
    for idx in _groups(names).values():
        w = cell[idx]; pi = pi0.copy()
        for _ in range(iters):
            q = P[idx] * (pi / pi0); q /= q.sum(1, keepdims=True); pi = np.clip((w[:, None] * q).sum(0) / max(w.sum(), 1e-9), 1e-6, None); pi /= pi.sum()
        Q[idx] = P[idx] * (pi / pi0) ** lam
    return _rebuild(Pj, Q, cell)


# Mạng nhỏ chỉnh độ lệch theo ảnh (thí nghiệm).
class DartRefiner:
    """v9 refine bước 1 (kiểu DART, NeurIPS 2024): module nhỏ g(s_ảnh) -> độ lệch logit b (8) cộng cho MỌI nút của ảnh.
    s_ảnh = log trung bình p(c|tb) (trọng số p_tb) + log số nút. g tuyến tính (chuẩn hoá s), học bằng CE trên nút có nhãn (L-BFGS, L2).
    Tăng cường DART: thêm 'ảnh giả' rút nút có nhãn theo tỉ lệ lớp ~ Dirichlet(0.5) để module thấy đủ kiểu dịch chuyển nhãn."""

    def __init__(self, n_aug=0, l2=1e-2, seed=0):
        self.n_aug, self.l2, self.seed = n_aug, l2, seed

    @staticmethod
    def _summ(P, w):
        m = (w[:, None] * P).sum(0) / max(w.sum(), 1e-9); return np.r_[np.log(np.clip(m, 1e-6, 1)), np.log(len(P))]

    def fit(self, Pj, y, names):
        from scipy.optimize import minimize
        P, cell = _cond(Pj); rng = np.random.default_rng(self.seed); S, Lg, Yl, Ki = [], [], [], []
        for idx in _groups(names).values():
            lab = idx[y[idx] < BG]
            if len(lab):
                S.append(self._summ(P[idx], cell[idx])); Lg.append(np.log(np.clip(P[lab], 1e-9, 1))); Yl.append(y[lab]); Ki.append(np.full(len(lab), len(S) - 1))
        pool = {c: np.flatnonzero(y == c) for c in range(BG)}; avail = [c for c in range(BG) if len(pool[c])]
        for _ in range(self.n_aug):
            pi = rng.dirichlet(np.full(len(avail), 0.5)); n = int(rng.integers(20, 120)); cs = rng.choice(avail, n, p=pi)
            nodes = np.array([rng.choice(pool[c]) for c in cs]); S.append(self._summ(P[nodes], cell[nodes])); Lg.append(np.log(np.clip(P[nodes], 1e-9, 1))); Yl.append(y[nodes]); Ki.append(np.full(n, len(S) - 1))
        S = np.array(S); self.mu, self.sd = S.mean(0), S.std(0) + 1e-6; Z = (S - self.mu) / self.sd; Lg = np.concatenate(Lg); Yl = np.concatenate(Yl); Ki = np.concatenate(Ki)
        Y1 = np.eye(BG)[Yl]; d = Z.shape[1]; n = len(Yl)

        def f(th):
            W, c = th[:BG * d].reshape(BG, d), th[BG * d:]; Zs = Lg + (Z @ W.T + c)[Ki]; Zs -= Zs.max(1, keepdims=True); E = np.exp(Zs); Q = E / E.sum(1, keepdims=True)
            loss = -(Y1 * np.log(np.clip(Q, 1e-12, 1))).sum() / n + self.l2 * (W ** 2).sum(); G = (Q - Y1) / n
            Gk = np.zeros((len(Z), BG)); np.add.at(Gk, Ki, G)
            return loss, np.r_[(Gk.T @ Z + 2 * self.l2 * W).ravel(), Gk.sum(0)]
        self.th = minimize(f, np.zeros(BG * d + BG), jac=True, method="L-BFGS-B", options=dict(maxiter=300)).x; self.d = d
        return self

    def __call__(self, Pj, names):
        P, cell = _cond(Pj); W, c = self.th[:BG * self.d].reshape(BG, self.d), self.th[BG * self.d:]; Q = P.copy()
        for idx in _groups(names).values():
            b = ((self._summ(P[idx], cell[idx]) - self.mu) / self.sd) @ W.T + c; Q[idx] = P[idx] * np.exp(b - b.max())
        return _rebuild(Pj, Q, cell)


# Nối các nhóm đặc trưng.
def assemble(parts, names):
    return np.concatenate([parts[n] for n in names], 1)


# Chọn loại mô hình cây.
def model(a, n_cls):
    if a.engine == "edl":
        return EDLBoost(a, n_cls)
    if a.engine == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=a.iters, max_depth=a.depth, learning_rate=a.lr, subsample=0.8, colsample_bytree=0.5, reg_lambda=1.0, min_child_weight=a.leaf / 4, tree_method="hist", random_state=SEED + getattr(a, "seed_i", 0), n_jobs=8,
                             objective="binary:logistic" if n_cls == 2 else "multi:softprob")
    if a.engine in ("rf", "et", "lr", "mlp"):                                     # so sánh thuật toán cho head (cùng đặc trưng, cùng OOF / CV); cần điền NaN
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        imp = SimpleImputer(strategy="median")
        if a.engine == "rf":
            from sklearn.ensemble import RandomForestClassifier
            return make_pipeline(imp, RandomForestClassifier(n_estimators=500, min_samples_leaf=a.leaf // 2, max_features="sqrt", n_jobs=8, random_state=SEED + getattr(a, "seed_i", 0)))
        if a.engine == "et":
            from sklearn.ensemble import ExtraTreesClassifier
            return make_pipeline(imp, ExtraTreesClassifier(n_estimators=500, min_samples_leaf=a.leaf // 2, max_features="sqrt", n_jobs=8, random_state=SEED + getattr(a, "seed_i", 0)))
        if a.engine == "lr":
            from sklearn.linear_model import LogisticRegression
            return make_pipeline(imp, StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
        from sklearn.neural_network import MLPClassifier
        return make_pipeline(imp, StandardScaler(), MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-2, early_stopping=True, max_iter=300, random_state=SEED + getattr(a, "seed_i", 0)))
    if a.engine == "tabpfn":                                                    # TabPFN v2: transformer tiền huấn luyện trên dữ liệu bảng TỔNG HỢP (không dữ liệu thật), học trong ngữ cảnh
        import torch
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier(n_estimators=a.tabpfn_n, device="cuda" if torch.cuda.is_available() else "cpu", ignore_pretraining_limits=True, random_state=SEED + getattr(a, "seed_i", 0))
    if a.engine == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=a.iters, max_depth=a.depth, num_leaves=2 ** a.depth, learning_rate=a.lr, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                              reg_lambda=1.0, min_child_samples=a.leaf, random_state=SEED + getattr(a, "seed_i", 0), n_jobs=8, verbose=-1)
    return HGB(max_depth=a.depth, learning_rate=a.lr, max_iter=a.iters, l2_regularization=1.0, min_samples_leaf=a.leaf, early_stopping=False, random_state=SEED + getattr(a, "seed_i", 0))


# Train cây.
def fit(a, X, y, classes):
    """Học cây trên nhãn đã đánh lại 0..k-1; trả hàm dự đoán (N, k) theo đúng thứ tự classes."""
    if getattr(a, "bag", 1.0) < 1:                                            # seed bagging: mỗi seed học trên một phần hàng ngẫu nhiên (HGB gần như tất định nếu không có)
        keep = np.sort(np.random.default_rng(SEED + 1000 + a.seed_i).choice(len(y), int(round(a.bag * len(y))), replace=False)); X, y = X[keep], y[keep]
    yy = np.searchsorted(classes, y); present = np.unique(yy); yy = np.searchsorted(present, yy); w = None   # lớp vắng trong fold (ASCH ít) -> bỏ, xác suất 0
    if a.cw_pow:
        c = np.bincount(yy).astype(float); w = ((c.sum() / np.maximum(c, 1)) ** a.cw_pow)[yy]; w = w / w.mean()
    m = model(a, len(present)); m = m.fit(X, yy, **({"sample_weight": w} if w is not None and a.engine not in ("rf", "et", "lr", "mlp", "tabpfn") else {})); cols = present[np.asarray(m.classes_).astype(int)]

    def pred(Xn):
        P = np.zeros((len(Xn), len(classes)), np.float32); P[:, cols] = m.predict_proba(Xn)
        return P
    return pred


# Một cấu hình head cây.
class Head:
    """Một cấu hình: học trên (parts, Y) nút train có nhãn, dự đoán xác suất chung 9 lớp."""

    def __init__(self, a, cfg, parts, Y):
        self.a, self.obj = a, None
        if getattr(a, "obj", "none") != "none":                                # v7 #18: học trên MỌI nút (có nhãn = 1, nền = 0), nhãn sạch của head lớp không bị đụng tới
            Xo = assemble(parts, OBJ_FEATS); mono = np.zeros(Xo.shape[1], int)
            if a.obj in ("mono", "mix"):
                mono[:2] = 1                                                   # không được đảo ý kiến detector / v5, chỉ chỉnh theo ngữ cảnh
            self.obj = HGB(max_depth=a.obj_depth, learning_rate=0.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=a.obj_leaf,
                           monotonic_cst=mono.tolist(), early_stopping=False, random_state=SEED).fit(Xo, (Y < BG).astype(int))
        self.kind, self.gfeat, self.cfeat = CFG[cfg]; lab = Y < BG; y = Y[lab]
        Xc = assemble(parts, self.cfeat)[lab]
        if self.kind == "flat" and getattr(a, "split_k", 0) > 1:               # tách lớp đa dạng (mặc định INFL) thành k lớp con = k-means trên PCA z của CHÍNH fold train
            from sklearn.cluster import KMeans
            sc = [CLASSES.index(c) for c in a.split_cls]; y2 = y.copy(); extra = []; self.merge = []
            for c in sc:
                mc = y == c; km = KMeans(a.split_k, n_init=10, random_state=SEED).fit(parts["z"][lab][mc][:, :a.split_dims])
                ids = [c] + [BG + 1 + len(extra) + i for i in range(a.split_k - 1)]; extra += ids[1:]; y2[mc] = np.array(ids)[km.labels_]
                self.merge.append((c, ids[1:])); print(f"      tách {CLASSES[c]} -> {a.split_k} lớp con: {np.bincount(km.labels_).tolist()} nút", flush=True)
            self.cls2 = np.array(list(range(BG)) + extra); self.flat2 = fit(a, Xc, y2, self.cls2); self.pairs = []
            self.flat = lambda X_: self._merge(self.flat2(X_))
            return
        if self.kind == "flat":
            self.flat = fit(a, Xc, y, np.arange(BG)); self.pairs = []
            for i, j in PAIRS.get(cfg, []):
                m = (y == i) | (y == j); self.pairs.append((i, j, fit(a, Xc[m], (y[m] == j).astype(int), np.array([0, 1]))))
            return
        g = GROUP_OF[y]; self.sub = [fit(a, Xc[g == k], y[g == k], np.array(grp)) for k, grp in enumerate((LOW, HIGH))]
        if self.kind == "tree":
            self.grp = fit(a, assemble(parts, self.gfeat)[lab], g, np.array([0, 1]))

    def _merge(self, P2):
        P = P2[:, :BG].copy(); col = {c: i for i, c in enumerate(self.cls2)}
        for c, subs in self.merge:
            P[:, c] += P2[:, [col[x] for x in subs]].sum(1)                     # cộng xác suất các lớp con về lớp gốc
        return P

    def joint(self, parts, B):
        P5 = softmax(B); pbg = P5[:, BG]; cell = 1 - pbg; Xc = assemble(parts, self.cfeat); out = np.zeros_like(P5)
        if self.obj is not None:                                               # thay / trộn p_tb của v5 bằng p(được gán nhãn), trộn theo log-odds
            q = np.clip(self.obj.predict_proba(assemble(parts, OBJ_FEATS))[:, 1], 1e-6, 1 - 1e-6); c0 = np.clip(cell, 1e-6, 1 - 1e-6)
            w = self.a.obj_w if self.a.obj == "mix" else 1.0; lo = w * np.log(q / (1 - q)) + (1 - w) * np.log(c0 / (1 - c0))
            cell = 1 / (1 + np.exp(-lo)); pbg = 1 - cell
        if self.kind == "flat":
            out[:, :BG] = cell[:, None] * self.flat(Xc)
            for i, j, pr in self.pairs:
                q = pr(Xc)[:, 1]; mass = out[:, i] + out[:, j]; out[:, i], out[:, j] = mass * (1 - q), mass * q
        else:
            ph = parts["ph"]
            if self.kind == "hard":
                ph = (ph > 0.5).astype(np.float32)
            elif self.kind == "tree":
                ph = self.grp(assemble(parts, self.gfeat))[:, 1]
            out[:, LOW] = (cell * (1 - ph))[:, None] * self.sub[0](Xc); out[:, HIGH] = (cell * ph)[:, None] * self.sub[1](Xc)
        out[:, BG] = pbg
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


REG_R = 400.0                                                                  # bán kính (px) cho L, đặt lại trong main theo --reg_r


# So với vùng lân cận.
def local_rel(K, B, Zp, r):
    """v7 #3 chuẩn hoá theo VÙNG: như R nhưng mặt bằng là trung bình có trọng số p_tb của các nút trong bán kính r px (kể cả chính nó), thay vì cả ảnh."""
    P = softmax(B); w = np.clip(P[:, :BG].sum(1), 1e-3, None); L = np.clip(B, -12, 0); XY = K[["x", "y"]].to_numpy(np.float32)
    out = np.zeros((len(K), Zp.shape[1] + B.shape[1]), np.float32)
    for _, idx in K.groupby("image_filename", sort=False).indices.items():
        d = np.linalg.norm(XY[idx, None] - XY[None, idx], axis=2); W = (d <= r) * w[idx][None]; W = W / W.sum(1, keepdims=True)
        out[idx, :Zp.shape[1]] = Zp[idx] - W @ Zp[idx]; out[idx, Zp.shape[1]:] = L[idx] - W @ L[idx]
    return out


# Đặc trưng 'thói quen gán nhãn'.
def policy_feats(K, cache):
    """T103 nhóm P — 'thói quen gán nhãn' (bác sĩ gán tế bào ĐỨNG RIÊNG, mỗi ảnh có 'ngân sách'): 0 log diện tích ô Voronoi của nhân gần nút (lưới 4 px),
    1 khoảng cách tới nhân KHÁC gần nhất, 2 cột 0 trừ trung vị ảnh, 3 log số nhân CellposeSAM của ảnh, 4 log số nút của ảnh, 5 log(số nút / số nhân). Lưu cache."""
    if cache.exists():
        return np.load(cache)
    nuc = pd.read_csv(WORK / "nuclei.csv", usecols=["image_filename", "cx", "cy"]); by = dict(tuple(nuc[nuc.image_filename.isin(set(K.image_filename))].groupby("image_filename")))
    XY = K[["x", "y"]].to_numpy(float); out = np.full((len(K), 6), np.nan, np.float32); gy, gx = np.mgrid[2:1024:4, 2:1024:4]; grid = np.c_[gx.ravel(), gy.ravel()]
    for f, idx in K.groupby("image_filename", sort=False).indices.items():
        n = len(idx); out[idx, 4] = np.log(n); t = by.get(f)
        if t is None or len(t) < 3:
            continue
        C = t[["cx", "cy"]].to_numpy(float); tr = cKDTree(C); xy = XY[idx]
        va = np.log(np.bincount(tr.query(grid)[1], minlength=len(C)) * 16.0 + 1); d2, j2 = tr.query(xy, 2); own = d2[:, 0] <= 10
        out[idx, 0] = va[j2[:, 0]]; out[idx, 1] = np.where(own, d2[:, 1], d2[:, 0]); out[idx, 2] = out[idx, 0] - np.median(out[idx, 0])
        out[idx, 3] = np.log(len(C)); out[idx, 5] = np.log(n / len(C))
    np.save(cache, out)
    return out


# Sửa lệch giữa train và test.
def ctx_from(Kt_ctx, Bc, Zc, K, B, Zp, R, A):
    """#2 · sửa lệch train/test: R (z, log p trừ mặt bằng ẢNH) và A[:, 4] (số nút trong 100 px) tính theo TẬP NÚT CỦA DETECTOR KHÁC (RT-DETR, như lúc
    train head) thay vì tập nút đang dự đoán (Co-DETR). Mặt bằng ảnh = trung bình có trọng số p_tb của các nút ngữ cảnh; nút đang xét giữ z / log p của chính nó."""
    Pc = softmax(Bc); wc = np.clip(Pc[:, :BG].sum(1), 1e-3, None); Lc = np.clip(Bc, -12, 0); L = np.clip(B, -12, 0)
    R = R.copy(); A = A.copy(); by = Kt_ctx.groupby("image_filename", sort=False).indices; XYc = Kt_ctx[["x", "y"]].to_numpy(float); XY = K[["x", "y"]].to_numpy(float)
    for f, idx in K.groupby("image_filename", sort=False).indices.items():
        j = by.get(f)
        if j is None or not len(j):
            continue
        ww = wc[j] / wc[j].sum(); R[idx, :Zp.shape[1]] = Zp[idx] - ww @ Zc[j]; R[idx, Zp.shape[1]:] = L[idx] - ww @ Lc[j]
        tr = cKDTree(XYc[j]); n = np.array([len(v) for v in tr.query_ball_point(XY[idx], 100)], np.float32)
        A[idx, 4] = n - (tr.query(XY[idx])[0] <= 8)                          # không tính nút ngữ cảnh trùng chính tế bào này (như bản gốc bỏ chính nó)
    return R, A


# Ghép mọi nhóm đặc trưng.
def make_parts(K, B, Zp, M, A, need_nb, Dk=None, extra=None):
    v, ph = v5_feats(B); R, I, C = image_rel(K, B, Zp); p = dict(v5=v, ph=ph, z=Zp, A=A, B=M, R=R, I=I, C=C, L=local_rel(K, B, Zp, REG_R), U=dir_feats(B))
    if Dk is not None:
        p["D"] = Dk
    p.update(extra or {})
    if "det" in p:                                                             # v7 #18: O = độ tin detector / v5 + thứ hạng TRONG ẢNH; pc = log p(c | tế bào)
        P5 = softmax(B); cell = np.clip(P5[:, :BG].sum(1), 1e-6, 1 - 1e-6); det = np.clip(p.pop("det").astype(np.float64), 1e-6, 1 - 1e-6)
        ld, lc = np.log(det / (1 - det)), np.log(cell / (1 - cell)); O = np.zeros((len(K), 6), np.float32)
        for _, idx in K.groupby("image_filename", sort=False).indices.items():
            n = len(idx); O[idx, 2] = (np.argsort(np.argsort(det[idx])) + 0.5) / n; O[idx, 3] = (np.argsort(np.argsort(cell[idx])) + 0.5) / n
            O[idx, 4] = np.log(n); O[idx, 5] = lc[idx] - lc[idx].mean()
        O[:, 0], O[:, 1] = ld, lc; p["O"] = O                                  # cột 0, 1 = logit det, logit p_tb v5 (ràng buộc đơn điệu +1 khi --obj mono / mix)
        p["pc"] = (np.log(np.clip(P5[:, :BG], 1e-9, None)) - np.log(cell)[:, None]).astype(np.float32)
    # T / Tc: log p 8 lớp của head text-anchored / head tuyến tính đối chứng (t95)
    if "K" in p:                                                               # Kr: điểm thuộc tính CONCH TRỪ mặt bằng ẢNH (như R) — "tế bào này N:C cao HƠN các tế bào khác trong ảnh"
        P5 = softmax(B); w = np.clip(P5[:, :BG].sum(1), 1e-3, None); Kr = np.zeros_like(p["K"])
        for _, idx in K.groupby("image_filename", sort=False).indices.items():
            ww = w[idx] / w[idx].sum(); Kr[idx] = p["K"][idx] - ww @ p["K"][idx]
        p["Kr"] = Kr
    if need_nb:
        p["nb"] = rings_of(K, B)
    return p


# Độ chính xác.
def acc(Pj, Y):
    lab = Y < BG; c = Pj[lab, :BG].argmax(1)
    return float((c == Y[lab]).mean()), float((GROUP_OF[c] == GROUP_OF[Y[lab]]).mean())


# Ghi file dự đoán.
def write_pred(a, cfg, Ke, Pe):
    """Như t76 predict: mọi detection thuộc một nút nhận p(c | tb) của nút; plab (= 1 − p_nền) giữ nguyên v5."""
    D = root(a); full = pd.read_csv(WORK / "stage4" / f"pred_{a.base}.csv"); pos = pd.Series(np.arange(len(Ke)), index=Ke.node_id.to_numpy())
    mem = pd.read_csv(D / "members.csv"); ri = pd.Series(np.arange(len(full)), index=full.node_id.to_numpy())[mem.node_id.to_numpy()].to_numpy()
    Pn = Pe[pos[mem.keeper.to_numpy()].to_numpy()]; Pc = Pn[:, :BG] / np.clip(Pn[:, :BG].sum(1, keepdims=True), 1e-8, None)
    cols = [f"logit_{c}" for c in range(BG)]; L = full[cols].to_numpy().copy(); L[ri] = np.log(Pc + 1e-8); full[cols] = L
    if getattr(a, "obj", "none") != "none":                                    # #18: plab = p(được gán nhãn) mới của nút đại diện
        pl = full.plab.to_numpy().copy(); pl[ri] = np.clip(Pn[:, :BG].sum(1), 1e-6, 1); full["plab"] = pl
    dst = WORK / "stage4" / f"pred_{a.base}_t90_{cfg}{a.suffix}.csv"; full.to_csv(dst, index=False, float_format="%.5f"); print(f"   -> {dst} ({len(ri)} detection)", flush=True)


# Giới hạn mức hiệu chỉnh.
def bound_corr(P, P5, c):
    """R1 (kiểu HieraNuc): chặn hiệu chỉnh của head so với v5 trong ±c logit cho p(c | tb): log p = log p5 + c·tanh((log p_head − log p5) / c). p_tb giữ nguyên."""
    cell = P[:, :BG].sum(1); pc = P[:, :BG] / np.clip(cell[:, None], 1e-9, None); q5 = P5[:, :BG] / np.clip(P5[:, :BG].sum(1, keepdims=True), 1e-9, None)
    L5 = np.log(q5 + 1e-9); L = L5 + c * np.tanh((np.log(pc + 1e-9) - L5) / c); q = np.exp(L - L.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
    out = P.copy(); out[:, :BG] = cell[:, None] * q
    return out


# Chọn nguồn xác suất theo lớp.
def mix_by_class(a, base, cvP, valP, cvd, cvg, dv, gv, vm, Ke, cv0):
    """v7 #8: CHỌN NGUỒN XÁC SUẤT THEO LỚP BẰNG CV. Với mỗi lớp c, đổi từ cấu hình --mix_base sang nguồn s nếu AP_c trên CV tăng trung bình >= --mix_min
    VÀ dương ở mọi fold có GT của lớp đó trừ tối đa 1 fold. KHÔNG dùng val để chọn; val chỉ để kiểm tra. Lưu ý: CV mAP của bản trộn hơi lạc quan vì chọn trên chính CV."""
    from t92_class_ap import class_ap
    from t51_submit import make_rows
    from t74_gnn_dedup import to_pred_frame

    def cap(d, P, g):
        b, Pc = to_pred_frame(d, P)
        r = class_ap(make_rows(b, Pc, 8, a.alpha, 100.0, 1.0, 8.0), g)
        return {k: (v if v >= 0 else np.nan) for k, v in r.items()}                 # torchmetrics trả -1 cho lớp không có GT trong fold
    print(f"\n=== #8 chọn nguồn theo lớp | gốc {base} | ứng viên {[c for c in cvP if c != base]}", flush=True)
    ap = {s: [cap(cvd[g], cvP[s][g], cvg[g]) for g in range(N_FOLDS)] for s in cvP}; choice = {c: base for c in CLASSES}; best = {c: 0.0 for c in CLASSES}; rows = []
    for s in cvP:
        if s == base:
            continue
        for k, c in enumerate(CLASSES):
            gs = np.array([ap[s][g][c] - ap[base][g][c] for g in range(N_FOLDS)]); ok = ~np.isnan(gs); n, pos = int(ok.sum()), int((gs[ok] > 0).sum())
            rows.append(dict(nguon=s, lop=c, cv_gain=np.nanmean(gs), fold_duong=f"{pos}/{n}"))
            if n and np.nanmean(gs) >= a.mix_min and pos >= n - 1 and np.nanmean(gs) > best[c]:
                choice[c], best[c] = s, float(np.nanmean(gs))
    T = pd.DataFrame(rows).pivot(index="lop", columns="nguon", values="cv_gain").reindex(CLASSES); F = pd.DataFrame(rows).pivot(index="lop", columns="nguon", values="fold_duong").reindex(CLASSES)
    print("AP từng lớp trên CV: thay đổi so với gốc (trung bình 5 fold) | số fold dương:\n" + T.round(4).astype(str).add(" | ").add(F).to_string(), flush=True)
    if a.mix_force:                                                              # chọn theo THIẾT KẾ (định trước), không theo CV: các lớp này lấy từ nguồn ứng viên đầu tiên
        src = [c for c in cvP if c != base][0]; choice = {c: (src if c in a.mix_force else base) for c in CLASSES}
        print(f"ÉP THEO THIẾT KẾ: {a.mix_force} lấy từ {src} (bảng CV ở trên chỉ để tham khảo)", flush=True)
    print("CHỌN:", {c: s for c, s in choice.items() if s != base} or "giữ nguyên gốc cho mọi lớp", flush=True)
    def mix(P):
        out = P[base].copy()
        for k, c in enumerate(CLASSES):
            out[:, k] = P[choice[c]][:, k]
        return out
    cvm = [fold_map(cvd[g], mix({s: cvP[s][g] for s in cvP}), cvg[g], a) for g in range(N_FOLDS)]; cvb = [fold_map(cvd[g], cvP[base][g], cvg[g], a) for g in range(N_FOLDS)]
    Pe = mix(valP); mb, mm = fold_map(dv, valP[base][vm], gv, a), fold_map(dv, Pe[vm], gv, a)
    print(f"== mix: CV {np.mean(cvm) - np.mean(cvb):+.4f} so với {base} ({int(sum(x > y for x, y in zip(cvm, cvb)))}/{N_FOLDS} fold dương, hơi lạc quan) | val mAP nút {mb:.4f} -> {mm:.4f} ({mm - mb:+.4f})", flush=True)
    if a.write:
        write_pred(a, "mix" + ("_" + "_".join(a.mix_force) if a.mix_force else ""), Ke, Pe)


# AP ở mức nút.
def node_ap(score, pos):
    o = np.argsort(-score, kind="stable"); t = pos[o]; tp = np.cumsum(t)
    return float((tp / np.arange(1, len(t) + 1) * t).sum() / max(t.sum(), 1))


# Đo nhóm đặc trưng nào quan trọng.
def perm_imp(hd, parts, B, Y, P0, g, rows, reps=3):
    """Mức quan trọng hoán vị theo NHÓM đặc trưng trên fold giữ lại g: xáo trộn các hàng của cả nhóm (giữ tương quan trong nhóm), đo mức tụt
    AUC của p(c) giữa các tế bào có nhãn (c vs mọi lớp khác) và AP mức nút của p(c, tế bào) trên mọi nút (kể cả nền). p_tb của v5 không bị xáo."""
    from sklearn.metrics import roc_auc_score
    lab = Y < BG

    def met(P):
        r = {"acc": float((P[lab, :BG].argmax(1) == Y[lab]).mean())}
        for c in range(BG):
            pos = Y == c
            if pos.sum() >= 5:
                r[f"AUC_{CLASSES[c]}"] = roc_auc_score(pos[lab], P[lab, c]); r[f"AP_{CLASSES[c]}"] = node_ap(P[:, c], pos)
        return r
    base = met(P0); rng = np.random.default_rng(SEED + g)
    for grp in hd.cfeat:
        ms = []
        for _ in range(reps):
            q = dict(parts); q[grp] = parts[grp][rng.permutation(len(Y))]; ms.append(met(hd.joint(q, B)))
        rows.append(dict(fold=g, nhom=grp, n_cot=parts[grp].shape[1], **{k: base[k] - np.mean([m[k] for m in ms]) for k in base}))


# Chương trình chính.
def main(a):
    global REG_R
    REG_R = a.reg_r; t0 = time.time(); D = root(a); K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum()); Kt = K.iloc[:nt].reset_index(drop=True); Ke = K.iloc[nt:].reset_index(drop=True)
    splits = sorted(Ke.split.unique()); vm = (Ke.split == "val").to_numpy(); Yt, Ye = Kt.Y.to_numpy(), Ke.Y.to_numpy()
    need_nb = any("nb" in (CFG[c][1] or []) for c in a.cfg); M = np.load(D / a.morph).astype(np.float32)
    raw = np.load(D / a.morph.replace(".npy", "_raw.npz")) if a.morph != "morph.npy" else None; A = ctx_feats(K, M, raw, a.ctx)
    print(f"hình thái B: {a.morph} (có mask {np.mean(M[:, 6] > 0):.1%} nút) | ngữ cảnh A: {a.ctx}", flush=True)
    print(f"nút: train {nt} (có nhãn {np.mean(Yt < BG):.1%}), val/test {len(Ke)} | loại A NaN {np.isnan(A[:, 0]).mean():.1%} | {time.time() - t0:.0f}s", flush=True)
    pca = D / f"t90_pca{a.pca}.npz"
    if not pca.exists():
        fit_pca(np.load(D / "z_train.npy", mmap_mode="r"), a.pca, pca)
    dt = aligned(a.oof, Kt, ["train"]); Bt = joint_logp(dt); Dk = dark_feats(K, D / "t90_dark.npy") if any("D" in CFG[c][2] for c in a.cfg) else None
    if Dk is not None:
        print(f"độ đậm nhân: có mask {np.mean(~np.isnan(Dk[:, 0])):.1%} nút", flush=True)
    X = {}
    if any("F" in CFG[c][2] for c in a.cfg):
        X["F"] = tex_feats(K, D / "t90_tex.npy"); print(f"nhóm F (chromatin / viền): có nhân {np.mean(np.isfinite(X['F'][:, 0])):.1%} nút", flush=True)
    if any("P" in CFG[c][2] for c in a.cfg):
        X["P"] = policy_feats(K, D / "t90_policy.npy"); print(f"nhóm P (thói quen gán nhãn): có nhân {np.mean(np.isfinite(X['P'][:, 0])):.1%} nút", flush=True)
    if any("E" in CFG[c][2] for c in a.cfg):
        X["E"] = endo_feats(K, D / "t90_endo.npy"); print(f"nhóm E (ENDO/SCC): có nhân {np.mean(np.isfinite(X['E'][:, 5])):.1%} nút", flush=True)
    for g, fn in (("T", f"t95_text_{a.text_enc}.npy"), ("Tc", f"t95_ctrl_{a.text_enc}.npy"), ("K", "t96_attr.npy"), ("Ki", "t96_imgpca.npy")):
        if g == "K" and any(x in CFG[c][2] for c in a.cfg for x in ("K", "Kr")):
            X[g] = np.load(D / fn).astype(np.float32); print(f"nhóm {g}: {fn} {X[g].shape}", flush=True); continue   # K: thuộc tính CONCH; Ki: đối chứng
        if any(g in CFG[c][2] for c in a.cfg):
            X[g] = np.load(D / fn).astype(np.float32); print(f"nhóm {g}: {fn} {X[g].shape}", flush=True)
    Pt = make_parts(Kt, Bt, apply_pca(np.load(D / "z_train.npy", mmap_mode="r"), pca), M[:nt], A[:nt], need_nb, None if Dk is None else Dk[:nt], {**{g: v[:nt] for g, v in X.items()}, **({"det": dt.det_score.to_numpy()} if a.obj != "none" else {})})
    if Dk is not None and a.probe:
        lab = Kt.Y.to_numpy() < BG; print(f"probe trên {lab.sum()} nút train có nhãn:", flush=True); probe(Pt["z"][lab], Pt["R"][lab], Dk[:nt][lab], Kt.fold.to_numpy()[lab])
    ev = []
    for f in range(N_FOLDS):                                                  # đặc trưng val/test theo TỪNG model v5 fold f
        df = aligned(a.base_fold.format(f=f), Ke, splits); Bf = joint_logp(df); Zf = apply_pca(np.load(D / f"z_eval_f{f}.npy", mmap_mode="r"), pca)
        pf = make_parts(Ke, Bf, Zf, M[nt:], A[nt:], need_nb, None if Dk is None else Dk[nt:], {**{g: v[nt:] for g, v in X.items()}, **({"det": df.det_score.to_numpy()} if a.obj != "none" else {})})
        if a.ctx_save:                                                         # #2: ngữ cảnh ảnh từ tập nút RT-DETR (t76/<ctx_save>) như lúc train
            Dc = WORK / "t76" / a.ctx_save; Kc = pd.read_csv(Dc / "keepers.csv"); Kce = Kc.iloc[int((Kc.split == "train").sum()):].reset_index(drop=True)
            Bc = joint_logp(aligned(a.ctx_base_fold.format(f=f), Kce, splits)); Zc = apply_pca(np.load(Dc / f"z_eval_f{f}.npy", mmap_mode="r"), pca)
            pf["R"], pf["A"] = ctx_from(Kce, Bc, Zc, Ke, Bf, Zf, pf["R"], pf["A"])
            if f == 0:
                print(f"#2 ngữ cảnh ảnh từ {a.ctx_save} ({len(Kce)} nút val/test, {Kce.image_filename.nunique()} ảnh) thay cho tập nút đang dự đoán ({len(Ke)} nút)", flush=True)
        ev.append((Bf, pf))
    print(f"đặc trưng xong ({time.time() - t0:.0f}s) | engine {a.engine} | depth {a.depth} iters {a.iters} lr {a.lr} leaf {a.leaf} cw_pow {a.cw_pow}", flush=True)
    ann = pd.read_csv(ANN_DIR / "train.csv")[["image_filename", "x", "y", "width", "height", "class"]]; gv = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]
    dv = aligned(a.base, Ke[vm], ["val"]); Bv = joint_logp(dv); P0 = softmax(Bv); m0 = fold_map(dv, P0, gv, a); a0, g0 = acc(P0, Ye[vm]); fold = Kt.fold.to_numpy()
    cv0 = {}
    for g in range(N_FOLDS):
        h = np.flatnonzero(fold == g); cv0[g] = fold_map(dt.iloc[h].reset_index(drop=True), softmax(Bt[h]), ann[ann.image_filename.isin(set(Kt.image_filename[h]))], a)
    rows = [dict(cfg="v5", cv_map=np.mean(list(cv0.values())), cv_gain=0.0, cv_pos="-", val_map=m0, val_gain=0.0, val_acc=a0, val_group_acc=g0)]
    print(f"v5: CV mAP {rows[0]['cv_map']:.4f} | val mAP (nút, không τ) {m0:.4f}, acc {a0:.3f}, acc nhóm {g0:.3f}", flush=True)
    cvP, valP, cvd, cvg = {}, {}, {}, {}
    for g in range(N_FOLDS):
        h = np.flatnonzero(fold == g); cvd[g] = dt.iloc[h].reset_index(drop=True); cvg[g] = ann[ann.image_filename.isin(set(Kt.image_filename[h]))]
    PI = []
    for cfg in a.cfg:
        gains = []; cvP[cfg] = {}; PI = []
        for g in range(N_FOLDS):
            tr, h = np.flatnonzero(fold != g), np.flatnonzero(fold == g)
            hd = Head(a, cfg, {k: v[tr] for k, v in Pt.items()}, Yt[tr]); Ph = hd.joint({k: v[h] for k, v in Pt.items()}, Bt[h])
            m = fold_map(cvd[g], Ph, cvg[g], a); gains.append(m - cv0[g]); cvP[cfg][g] = Ph
            if a.perm:
                perm_imp(hd, {k: v[h] for k, v in Pt.items()}, Bt[h], Yt[h], Ph, g, PI)
            print(f"   {cfg} CV fold {g}: v5 {cv0[g]:.4f} -> {m:.4f} ({m - cv0[g]:+.4f}) ({time.time() - t0:.0f}s)", flush=True)
        if a.perm and PI:
            RES.mkdir(parents=True, exist_ok=True); T = pd.DataFrame(PI); T.to_csv(RES / f"perm_{cfg}{a.suffix}.csv", index=False, float_format="%.5f"); M_ = T.groupby("nhom", sort=False).mean(numeric_only=True)
            M_["AP_TB8"] = M_[[c for c in M_ if c.startswith("AP_")]].mean(1); M_["AUC_TB8"] = M_[[c for c in M_ if c.startswith("AUC_")]].mean(1)
            pd.set_option("display.width", 250)
            print(f"\n== {cfg}: MỨC QUAN TRỌNG HOÁN VỊ theo nhóm (tụt khi xáo nhóm đó, TB 5 fold x 3 lần; lớn = head dựa nhiều)\n"
                  + M_[["n_cot", "AUC_ASCUS", "AP_ASCUS", "AUC_ASCH", "AP_ASCH", "AUC_TB8", "AP_TB8", "acc"]].round(4).to_string(), flush=True)
            print("   (tất cả các lớp) ΔAUC:\n" + M_[[c for c in M_ if c.startswith("AUC_") and c != "AUC_TB8"]].round(4).to_string(), flush=True)
        if a.save_oof:                                                          # xác suất OOF v6 + v5 trên nút train (cho an_prob_profile.py)
            O = np.zeros((nt, BG + 1)); [O.__setitem__(np.flatnonzero(fold == g), cvP[cfg][g]) for g in range(N_FOLDS)]
            Q = softmax(Bt); df_ = Kt[["node_id", "image_filename", "fold"]].copy(); df_["Y"] = Yt
            for c in range(BG + 1):
                df_[f"v6_{c}"] = O[:, c]
            for c in range(BG + 1):
                df_[f"v5_{c}"] = Q[:, c]
            dst = WORK / "stage4" / f"oof_t90_{cfg}{a.suffix}.csv"; df_.to_csv(dst, index=False, float_format="%.6f"); print(f"   -> {dst}", flush=True)
        hd = Head(a, cfg, Pt, Yt); Pe = np.mean([hd.joint(p, Bf) for Bf, p in ev], 0); valP[cfg] = Pe
        mv = fold_map(dv, Pe[vm], gv, a); av, gg = acc(Pe[vm], Ye[vm])
        rows.append(dict(cfg=cfg, cv_map=np.mean(list(cv0.values())) + np.mean(gains), cv_gain=np.mean(gains), cv_pos=f"{int((np.array(gains) > 0).sum())}/{N_FOLDS}", val_map=mv, val_gain=mv - m0, val_acc=av, val_group_acc=gg))
        print(f"== {cfg}: CV {np.mean(gains):+.4f} ({rows[-1]['cv_pos']} fold dương) | val mAP {mv:.4f} ({mv - m0:+.4f}), acc {a0:.3f}->{av:.3f}, acc nhóm {g0:.3f}->{gg:.3f}", flush=True)
        if a.write:
            write_pred(a, cfg, Ke, Pe)
        if a.tv:                                                               # TV: head HỌC THÊM trên nút val có nhãn (đặc trưng = trung bình 5 model fold), chỉ cho bản nộp
            Pv_ = {k: np.mean([p[k] for _, p in ev], 0)[vm] for k in Pt}
            Ptv = {k: np.concatenate([Pt[k], Pv_[k]], 0) for k in Pt}; Ytv = np.concatenate([Yt, Ye[vm]])
            hdv = Head(a, cfg, Ptv, Ytv); Pe_tv = np.mean([hdv.joint(p, Bf) for Bf, p in ev], 0)
            print(f"== {cfg} TV: head học trên {int((Yt < BG).sum())} + {int((Ye[vm] < BG).sum())} nút có nhãn (train + val); val không còn đo được", flush=True)
            if a.write:
                write_pred(a, cfg + "_tv", Ke, Pe_tv)
        RES.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(RES / f"results{a.suffix}.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200); print("\n" + pd.DataFrame(rows).round(4).to_string(index=False)); print("->", RES / f"results{a.suffix}.csv", flush=True)
    if a.refine:                                                              # v9: hiệu chỉnh theo dịch chuyển nhãn TỪNG ẢNH (EM / DART), chấm bằng CV mAP có det
        base = a.cfg[0]; b0 = [fold_map(cvd[g], cvP[base][g], cvg[g], a) for g in range(N_FOLDS)]; rows = []
        O = np.zeros((nt, BG + 1)); [O.__setitem__(np.flatnonzero(fold == g), cvP[base][g]) for g in range(N_FOLDS)]
        nm_t, nm_e = Kt.image_filename.to_numpy(), Ke.image_filename.to_numpy(); pi0 = np.bincount(Yt[Yt < BG], minlength=BG) / max((Yt < BG).sum(), 1)
        for sp in a.refine:
            kind, val = sp.split(":"); val = float(val); d_ = []
            for g in range(N_FOLDS):
                h = np.flatnonzero(fold == g); tr = np.flatnonzero(fold != g)
                R_ = em_refine(cvP[base][g], nm_t[h], pi0, val) if kind == "em" else DartRefiner(int(val), seed=SEED).fit(O[tr], Yt[tr], nm_t[tr])(cvP[base][g], nm_t[h])
                d_.append(fold_map(cvd[g], R_, cvg[g], a) - b0[g])
            Pv_ = em_refine(valP[base], nm_e, pi0, val) if kind == "em" else DartRefiner(int(val), seed=SEED).fit(O, Yt, nm_t)(valP[base], nm_e); mv = fold_map(dv, Pv_[vm], gv, a)
            rows.append(dict(refine=sp, cv_delta=np.mean(d_), fold_duong=int((np.array(d_) > 0).sum()), **{f"f{g}": x for g, x in enumerate(d_)}, val_nut=mv))
            print(f"== refine {sp}: ΔCV so với {base} {np.mean(d_):+.4f} ({rows[-1]['fold_duong']}/{N_FOLDS} fold dương) [{' '.join(f'{x:+.4f}' for x in d_)}] | val nút {mv:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if a.write:
                write_pred(a, f"{base}_ref_" + sp.replace(":", "").replace(".", "p"), Ke, Pv_)
        print("\n" + pd.DataFrame(rows).sort_values("cv_delta", ascending=False).round(4).to_string(index=False), flush=True)
    if a.btw:                                                                 # v9: điểm lưng chừng chấm bằng CV mAP CÓ det (fold_map), không train lại
        base = a.cfg[0]; b0 = [fold_map(cvd[g], cvP[base][g], cvg[g], a) for g in range(N_FOLDS)]; rows = []
        for sp in a.btw:
            d_ = [fold_map(cvd[g], btw_apply(cvP[base][g], sp), cvg[g], a) - b0[g] for g in range(N_FOLDS)]; Pv_ = btw_apply(valP[base], sp); mv = fold_map(dv, Pv_[vm], gv, a)
            rows.append(dict(btw=sp, cv_delta=np.mean(d_), fold_duong=int((np.array(d_) > 0).sum()), **{f"f{g}": x for g, x in enumerate(d_)}, val_nut=mv))
            print(f"== btw {sp}: ΔCV so với {base} {np.mean(d_):+.4f} ({rows[-1]['fold_duong']}/{N_FOLDS} fold dương) [{' '.join(f'{x:+.4f}' for x in d_)}] | val nút {mv:.4f}", flush=True)
            if a.write:
                write_pred(a, f"{base}_btw_" + sp.replace(":", "").replace("+", "_").replace(".", "p"), Ke, Pv_)
        print("\n" + pd.DataFrame(rows).sort_values("cv_delta", ascending=False).round(4).to_string(index=False), flush=True)
    if a.bounds:                                                              # R1b: giới hạn tanh cho cấu hình đầu tiên, không train lại
        base = a.cfg[0]; P5v = np.mean([softmax(Bf) for Bf, _ in ev], 0); rows = []
        for c in a.bounds:
            nm = f"{base}_b{c:g}"; cvP[nm] = {}; gains = []
            for g in range(N_FOLDS):
                h = np.flatnonzero(fold == g); cvP[nm][g] = bound_corr(cvP[base][g], softmax(Bt[h]), c); gains.append(fold_map(cvd[g], cvP[nm][g], cvg[g], a) - cv0[g])
            valP[nm] = bound_corr(valP[base], P5v, c); mv = fold_map(dv, valP[nm][vm], gv, a); av, _ = acc(valP[nm][vm], Ye[vm])
            rows.append(dict(cfg=nm, cv_gain=np.mean(gains), cv_pos=f"{int((np.array(gains) > 0).sum())}/{N_FOLDS}", val_map=mv, val_acc=av))
            print(f"== {nm}: CV {np.mean(gains):+.4f} ({rows[-1]['cv_pos']} fold dương) | val mAP nút {mv:.4f} ({mv - m0:+.4f}), acc {av:.3f}", flush=True)
            if a.write:
                write_pred(a, nm, Ke, valP[nm])
    if a.mix:
        mix_by_class(a, a.mix_base, cvP, valP, cvd, cvg, dv, gv, vm, Ke, cv0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", nargs="+", default=list(CFG), choices=list(CFG)); ap.add_argument("--engine", choices=["hgb", "xgb", "lgbm", "rf", "et", "lr", "mlp", "tabpfn", "edl"], default="hgb"); ap.add_argument("--edl_lam", type=float, default=0.01, help="engine edl: hệ số phạt evidence lớp sai"); ap.add_argument("--perm", action="store_true", help="đo mức quan trọng hoán vị theo nhóm đặc trưng trong CV"); ap.add_argument("--save_oof", action="store_true", help="lưu xác suất OOF v6 / v5 trên nút train -> stage4/oof_t90_<cfg><suffix>.csv"); ap.add_argument("--tabpfn_n", type=int, default=4, help="số bản TabPFN (hoán vị đặc trưng) trung bình")
    ap.add_argument("--depth", type=int, default=3); ap.add_argument("--iters", type=int, default=300); ap.add_argument("--lr", type=float, default=0.05); ap.add_argument("--leaf", type=int, default=40)
    ap.add_argument("--cw_pow", type=float, default=0.0, help="trọng số lớp (tổng/số mẫu)^pow; 0 = không, để τ của t51 lo tần suất lớp"); ap.add_argument("--pca", type=int, default=64)
    ap.add_argument("--save", default="ms_bg"); ap.add_argument("--oof", default="MS_bg_oofall"); ap.add_argument("--base", default="MS_bg"); ap.add_argument("--base_fold", default="MS_bg_f{f}")
    ap.add_argument("--alpha", type=float, default=1.25); ap.add_argument("--write", action="store_true", help="ghi stage4/pred_<base>_t90_<cfg><suffix>.csv (val + test) cho t51")
    ap.add_argument("--probe", action="store_true", help="in R² đoán độ đậm nhân từ z (UNI2-h đã thấy độ đậm chưa)")
    ap.add_argument("--text_enc", default="biomedclip", help="đuôi file t95_text_<enc>.npy cho nhóm T / Tc")
    ap.add_argument("--reg_r", type=float, default=400.0, help="bán kính (px) chuẩn hoá theo vùng L (v7 #3)")
    ap.add_argument("--obj", default="none", choices=["none", "full", "mono", "mix"], help="v7 #18 head 'được gán nhãn': none = p_tb của v5 (v6); full = thay hẳn; mono = thay, ràng buộc đơn điệu; mix = mono trộn log-odds với v5")
    ap.add_argument("--obj_w", type=float, default=0.5); ap.add_argument("--obj_leaf", type=int, default=200); ap.add_argument("--obj_depth", type=int, default=3)
    ap.add_argument("--mix", action="store_true", help="v7 #8: chọn nguồn xác suất theo lớp bằng AP từng lớp trên CV")
    ap.add_argument("--mix_base", default="flat_allR"); ap.add_argument("--mix_force", nargs="*", default=[], help="ép các lớp này lấy từ nguồn ứng viên (theo thiết kế), ví dụ ENDO SCC"); ap.add_argument("--mix_min", type=float, default=0.005, help="AP lớp trên CV phải tăng ít nhất mức này mới đổi nguồn")
    ap.add_argument("--morph", default="morph.npy", help="v7: morph_prompt.npy = mask SAM theo điểm RT-DETR (t102)")
    ap.add_argument("--ctx", choices=["cellpose", "prompt"], default="cellpose", help="nguồn 'nhân của ảnh' cho A2–A4: CellposeSAM (v6) hay mask SAM của các nút (v7)")
    ap.add_argument("--bounds", type=float, nargs="*", default=[], help="R1b: giới hạn tanh ±c cho hiệu chỉnh của cấu hình đầu tiên so với v5, ví dụ 1 2 3; kết hợp --mix --mix_base <cfg>_b1 để chọn c theo lớp bằng CV")
    ap.add_argument("--tv", action="store_true", help="bản nộp: head học thêm trên nút val có nhãn (ghi pred <cfg>_tv<suffix>); KHÔNG còn đánh giá được trên val")
    ap.add_argument("--seed_i", type=int, default=0, help="chỉ số seed (cộng vào SEED của engine + chọn hàng khi --bag < 1)"); ap.add_argument("--bag", type=float, default=1.0, help="tỉ lệ hàng mỗi model học (seed bagging), ví dụ 0.9")
    ap.add_argument("--refine", nargs="*", default=[], help="v9: hiệu chỉnh theo từng ảnh, em:λ (EM prior adaptation, λ = hệ số co) hoặc dart:N (module DART, N ảnh giả Dirichlet), ví dụ em:0.5 em:1 dart:0 dart:2000")
    ap.add_argument("--btw", nargs="*", default=[], help="v9: chấm điểm lưng chừng bằng CV mAP có det, dạng LỚP:kiểu:w (geo|add|ud), nối nhiều lớp bằng +, ví dụ ASCH:ud:0.5 ASCH:ud:0.5+HSIL:ud:0.5")
    ap.add_argument("--suffix", default="", help="hậu tố tên file pred / results, ví dụ _cw05")
    ap.add_argument("--ctx_save", default="", help="#2: lấy mặt bằng ảnh (R) và số nút lân cận (A[:, 4]) từ tập nút của t76/<ctx_save> (ví dụ ms_bg = RT-DETR) khi dự đoán val/test")
    ap.add_argument("--ctx_base_fold", default="MS_bg_f{f}", help="#2: file pred v5 từng fold trên tập nút ngữ cảnh")
    ap.add_argument("--split_k", type=int, default=0, help="tách mỗi lớp trong --split_cls thành k lớp con (k-means trên PCA z, trong từng fold train); 0/1 = tắt")
    ap.add_argument("--split_cls", nargs="+", default=["INFL"]); ap.add_argument("--split_dims", type=int, default=32, help="số chiều PCA z dùng để phân cụm")
    main(ap.parse_args())
