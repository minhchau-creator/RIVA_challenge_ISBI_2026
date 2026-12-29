"""LỐI TẮT MÀU: xoá "hướng màu" (độ xanh bào tương) khỏi z ĐÓNG BĂNG của v5 bằng INLP (Ravfogel et al., ACL 2020) rồi train lại head.
Phát hiện (t72 + đo màu): v5 gọi tế bào bào tương XANH là INFL, HỒNG là NILM. Trên train độ xanh tách NILM/INFL AUC 0.66 (tương quan giả
theo slide), trên val chỉ 0.51, nhưng dự đoán của v5 trên val vẫn bám độ xanh (AUC 0.66).
Câu hỏi: nếu z không còn chứa thông tin độ xanh theo hướng tuyến tính, head có phân NILM / INFL (và mAP~) tốt hơn trên val không?

Độ xanh của mỗi mẫu = (B - R) / (B + R) trên các pixel không phải nền trắng trong ô 80 px quanh tâm (cache <RIVA3_WORK>/t73/<save>_blue.npy).
INLP (mỗi fold, trên mẫu train của fold): lặp n lần: hồi quy ridge z -> độ xanh, w = hướng hệ số (chuẩn hoá), chiếu z <- z - (z·w) w.
  --within_class (mặc định bật): trừ trung bình theo NHÃN của cả z và độ xanh trước khi hồi quy -> chỉ xoá phần màu KHÔNG giải thích bởi nhãn
  (tránh xoá luôn thông tin INFL thật). Phép chiếu áp cho mọi mẫu (train / giữ lại / val).
Head: Linear 9 lớp, loss / sampler / chọn bước y hệt t65 'linear' -> so công bằng 'raw' (z gốc) với 'inlp<n>'.
Báo cáo: R² dự đoán độ xanh từ z (giữ lại) trước / sau; mAP~, macro-F1, AP NILM / INFL (val RIVA, giữ lại); AUC độ xanh của p(INFL) dự đoán
  trên tế bào NILM + INFL thật của val (càng gần 0.5 = càng ít dựa vào màu); AUC p(INFL) tách INFL thật / NILM thật.
Chạy:  python src/ablation_study/t73_inlp_color.py --save ms_bg --iters 0 1 3 8
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import WORK, OUT, N_FOLDS, CLASSES                       # noqa: E402
from t62_mslora import raw_image                                    # noqa: E402
from t65_text_head import train_head, evaluate, D_DIR as T65         # noqa: E402

N = len(CLASSES); NILM, INFL = CLASSES.index("NILM"), CLASSES.index("INFL")
D_DIR, RES = WORK / "t73", OUT / "t73_inlp_color"


def blueness(tab, r=40):
    out = np.full(len(tab), np.nan)
    for f, idx in tab.groupby("image_filename").indices.items():
        a = np.asarray(raw_image(f), dtype=np.float32)
        for i in idx:
            x, y = int(tab.x.iat[i]), int(tab.y.iat[i])
            c = a[max(0, y - r):y + r, max(0, x - r):x + r].reshape(-1, 3)
            c = c[c.mean(1) < 235]
            if len(c) >= 50:
                R, B = c[:, 0].mean(), c[:, 2].mean()
                out[i] = (B - R) / (B + R + 1e-6)
    return out


def inlp(Z, b, lab, idx, n, within):
    """Trả ma trận chiếu P (D, D) sau n vòng, học trên chỉ số idx (mẫu có độ xanh)."""
    D = Z.shape[1]; P = np.eye(D, dtype=np.float32)
    X, y = Z[idx].astype(np.float64), b[idx].astype(np.float64)
    if within:
        for c in np.unique(lab[idx]):
            m = lab[idx] == c
            X[m] -= X[m].mean(0); y[m] -= y[m].mean()
    for _ in range(n):
        w = Ridge(alpha=10.0).fit(X @ P, y).coef_
        w = (P @ w); w /= np.linalg.norm(w) + 1e-12
        P = P @ (np.eye(D, dtype=np.float32) - np.outer(w, w).astype(np.float32))   # w nằm trong ảnh của P -> bỏ hướng w
    return P


def r2(Z, b, tr, te):
    m = Ridge(alpha=10.0).fit(Z[tr], b[tr]); p = m.predict(Z[te])
    return float(1 - ((b[te] - p) ** 2).sum() / ((b[te] - b[te].mean()) ** 2).sum())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default="ms_bg"); ap.add_argument("--iters", type=int, nargs="+", default=[0, 1, 3, 8])
    ap.add_argument("--no_within", action="store_true", help="xoá cả phần màu tương quan với nhãn (mạnh tay hơn)")
    ap.add_argument("--folds", type=int, nargs="*", default=[]); ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--bs", type=int, default=512); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--neg_frac", type=float, default=0.25); ap.add_argument("--eval_every", type=int, default=250)
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    tab = pd.read_csv(T65 / f"{a.save}_table.csv")
    D_DIR.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    bf = D_DIR / f"{a.save}_blue.npy"
    if bf.exists():
        b = np.load(bf)
    else:
        t0 = time.time(); print(f"tính độ xanh cho {len(tab)} mẫu ...", flush=True)
        b = blueness(tab); np.save(bf, b); print(f"   xong ({time.time() - t0:.0f}s) -> {bf}", flush=True)
    lab = tab.label.to_numpy()
    gt = (tab.gid.to_numpy() >= 0)
    ni = gt & np.isin(lab, [NILM, INFL]) & np.isfinite(b)
    for sp, m in (("train", tab.fold.to_numpy() >= 0), ("val", tab.fold.to_numpy() == -1)):
        s = ni & m
        print(f"AUC độ xanh tách INFL / NILM thật ({sp}): {roc_auc_score(lab[s] == INFL, b[s]):.3f}  (n = {s.sum()})")
    rows = []
    for f in (a.folds or range(N_FOLDS)):
        d = np.load(T65 / f"{a.save}_fold{f}.npz"); Z0 = d["Z"].astype(np.float32)
        tr = np.flatnonzero((tab.fold >= 0) & (tab.fold != f)); ho = np.flatnonzero(tab.fold == f); va = np.flatnonzero(tab.fold == -1)
        fit_idx = tr[np.isfinite(b[tr]) & (lab[tr] >= 0)]
        ho_b = ho[np.isfinite(b[ho])]
        for n in a.iters:
            t0 = time.time()
            P = inlp(Z0, b, lab, fit_idx, n, not a.no_within) if n else np.eye(Z0.shape[1], dtype=np.float32)
            Z = Z0 @ P
            rr = r2(Z, np.nan_to_num(b), fit_idx, ho_b)
            head = train_head("linear", Z, tab, tr, ho, None, a, dev)
            for sp, ix in (("holdout", ho), ("valRIVA", va)):
                if not len(ix):
                    continue
                with torch.no_grad():
                    lg = head(torch.as_tensor(Z[ix], dtype=torch.float32, device=dev)).cpu().numpy()
                m = evaluate(lg, tab.iloc[ix])
                p = torch.softmax(torch.as_tensor(lg), 1).numpy()
                s = ni[ix]
                pinfl = p[s, INFL] / (p[s, INFL] + p[s, NILM] + 1e-12)
                m["auc_INFL_vs_NILM"] = float(roc_auc_score(lab[ix][s] == INFL, pinfl)) if s.sum() > 10 else np.nan
                m["auc_blue_of_pINFL"] = float(roc_auc_score(b[ix][s] > np.median(b[ix][s]), pinfl)) if s.sum() > 10 else np.nan
                rows.append(dict(fold=f, variant=f"inlp{n}" if n else "raw", split=sp, r2_blue=rr, **m))
            v = rows[-1]
            print(f"fold {f} {('inlp' + str(n)) if n else 'raw':7s} | R² độ xanh {rr:+.3f} | val RIVA mAP~ {v['mAP_proxy']:.4f} F1 {v['macro_f1']:.4f}"
                  f" AP NILM {v['AP_NILM']:.3f} INFL {v['AP_INFL']:.3f} | AUC INFL/NILM {v['auc_INFL_vs_NILM']:.3f} | AUC màu của p(INFL) {v['auc_blue_of_pINFL']:.3f}"
                  f" ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows); df.to_csv(RES / f"{a.save}_results.csv", index=False, float_format="%.4f")
    cols = ["r2_blue", "mAP_proxy", "macro_f1", "auc_bg", "auc_INFL_vs_NILM", "auc_blue_of_pINFL"] + [f"AP_{c}" for c in CLASSES]
    pd.set_option("display.width", 260)
    for sp in ("holdout", "valRIVA"):
        print(f"\n== TRUNG BÌNH {df.fold.nunique()} fold · {sp}  (auc_blue_of_pINFL gần 0.5 = ít dựa vào màu)")
        print(df[df.split == sp].groupby("variant", sort=False)[cols].mean().round(4).to_string())
    print("->", RES / f"{a.save}_results.csv")
