"""THỬ · HIỆU CHỈNH XÁC SUẤT thay / chồng lên head cây HGB (ý của thầy: 8 nhãn nằm trên 1 THANG Bethesda, không rời rạc). CPU ~2–5 phút.
Các khối hiệu chỉnh (đầu vào = log p(c | tế bào) 8 lớp của v5 hoặc v6; p_tb giữ nguyên):
  temp   : q = softmax(log p / T)                                    (1 tham số)
  vector : q = softmax(w ⊙ log p + b)                                 (16 tham số; = calib 'vector' của t68)
  dir    : q = softmax(W · log p + b), W 8×8 đầy đủ, phạt ODIR         (Dirichlet calibration, Kull et al. NeurIPS 2019)
           -> W ngoài đường chéo cho phép CHUYỂN khối xác suất giữa các lớp (vd HSIL + INFL -> ASCH), thứ hạng trong lớp đổi được
  dir_ord: như dir nhưng nhãn đích MỀM THEO THANG Bethesda (nhãn gần trên thang nhận một phần xác suất):
           thang: NILM 0 · ENDO 0 · INFL 0.5 · ASCUS 1 · LSIL 2 · ASCH 3 · HSIL 4 · SCC 5
           đích(c | y) = (1 − ε)·[c = y] + ε·softmax_c(−|s_c − s_y| / σ)   (ε = 0.2, σ = 1)
Đánh giá CV theo 5 fold (fit trên 4 fold OOF, đo fold còn lại): AP mức nút q(c)·p_tb (mọi nút kể cả nền), NLL, ECE, macro-F1, argmax từng lớp.
Sau đó fit trên toàn bộ OOF -> áp vào pred val/test -> ghi pred_<base>_cal_<khối>.csv cho t51.
Vào: stage4/oof_t90_flat_allR_an.csv (t90 --save_oof), stage4/pred_MS_bgC.csv (v5), stage4/pred_MS_bgC_t90_flat_allR_cw0.csv (v6).
Chạy: python -u src/ablation_study/an_dircal.py   (sau khi source môi trường)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, CLASSES   # noqa: E402

K = len(CLASSES)
SEV = {"NILM": 0.0, "ENDO": 0.0, "INFL": 0.5, "ASCUS": 1.0, "LSIL": 2.0, "ASCH": 3.0, "HSIL": 4.0, "SCC": 5.0}
S = np.array([SEV[c] for c in CLASSES]); EPS, SIG = 0.2, 1.0
BASES = {"v5": "MS_bgC", "v6": "MS_bgC_t90_flat_allR_cw0"}
METHODS = ["none", "temp", "vector", "dir", "dir_ord"]
L_OD, L_B = 1e-2, 1e-3          # phạt ODIR: ngoài đường chéo / bias (trên mỗi mẫu)


def soft_targets(y):
    D = -np.abs(S[None, :] - S[:, None]) / SIG; G = np.exp(D - D.max(1, keepdims=True)); G /= G.sum(1, keepdims=True)
    return (1 - EPS) * np.eye(K)[y] + EPS * G[y]


def softmax(Z):
    Z = Z - Z.max(1, keepdims=True); E = np.exp(Z); return E / E.sum(1, keepdims=True)


class Cal:
    def __init__(self, kind):
        self.kind = kind

    def _unpack(self, th):
        if self.kind == "temp":
            return np.eye(K) / np.exp(th[0]), np.zeros(K)
        if self.kind == "vector":
            return np.diag(th[:K]), th[K:]
        return th[:K * K].reshape(K, K), th[K * K:]

    def fit(self, L, y, w=None):
        if self.kind == "none":
            return self
        T = soft_targets(y) if self.kind == "dir_ord" else np.eye(K)[y]; n = len(y); w = np.ones(n) if w is None else w; w = w / w.sum()
        th0 = {"temp": np.zeros(1), "vector": np.r_[np.ones(K), np.zeros(K)]}.get(self.kind, np.r_[np.eye(K).ravel(), np.zeros(K)])
        off = ~np.eye(K, dtype=bool)

        def f(th):
            W, b = self._unpack(th); Q = softmax(L @ W.T + b); lq = np.log(np.clip(Q, 1e-12, 1))
            loss = -(w[:, None] * T * lq).sum(); G = w[:, None] * (Q - T)          # dCE/dZ
            if self.kind == "temp":
                gW = -(G * (L / np.exp(th[0]))).sum(); return loss, np.array([gW])
            gWfull = G.T @ L; gb = G.sum(0)
            if self.kind == "vector":
                return loss, np.r_[np.diag(gWfull), gb]
            loss += L_OD * (W[off] ** 2).sum() + L_B * (b ** 2).sum(); gWfull = gWfull + 2 * L_OD * W * off; gb = gb + 2 * L_B * b
            return loss, np.r_[gWfull.ravel(), gb]
        self.th = minimize(f, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=500)).x
        return self

    def __call__(self, L):
        if self.kind == "none":
            return softmax(L)
        W, b = self._unpack(self.th); return softmax(L @ W.T + b)


def node_ap(score, pos):
    o = np.argsort(-score, kind="stable"); t = pos[o]; tp = np.cumsum(t)
    return float((tp / np.arange(1, len(t) + 1) * t).sum() / max(t.sum(), 1))


def ece(Q, y, nb=15):
    c = Q.max(1); ok = Q.argmax(1) == y; bins = np.minimum((c * nb).astype(int), nb - 1)
    return float(sum(abs(ok[bins == k].mean() - c[bins == k].mean()) * (bins == k).mean() for k in range(nb) if (bins == k).any()))


def metrics(Q, ptb, y, lab):
    ql, yl = Q[lab], y[lab]; z = ql.argmax(1)
    rec = np.array([np.mean(z[yl == c] == c) if (yl == c).any() else np.nan for c in range(K)])
    prec = np.array([np.mean(yl[z == c] == c) if (z == c).any() else 0 for c in range(K)]); f1 = np.nan_to_num(2 * rec * prec / np.maximum(rec + prec, 1e-9))
    ap = [node_ap(Q[:, c] * ptb, y == c) for c in range(K)]
    return dict(AP8=np.mean(ap), **{f"AP_{c}": a for c, a in zip(CLASSES, ap)}, NLL=float(-np.log(np.clip(ql[np.arange(len(yl)), yl], 1e-12, 1)).mean()),
                ECE=ece(ql, yl), macroF1=float(f1.mean()), acc=float((z == yl).mean()), **{f"R_{c}": r for c, r in zip(CLASSES, rec)})


def logp(P):
    return np.log(np.clip(P, 1e-9, 1))


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    f = WORK / "stage4" / "oof_t90_flat_allR_an.csv"
    if not f.exists():
        sys.exit(f"[cal] thiếu {f} -> chạy t90 --save_oof trước")
    O = pd.read_csv(f); y = O.Y.to_numpy(int); fold = O.fold.to_numpy(); lab = y < K
    print(f"[cal] OOF train: {len(O)} nút, {lab.sum()} có nhãn; thang Bethesda {SEV}", flush=True)
    rows, full = [], {}
    for t in ("v5", "v6"):
        J = O[[f"{t}_{c}" for c in range(K)]].to_numpy(); ptb = J.sum(1); L = logp(J / np.clip(ptb[:, None], 1e-12, None))
        for m in METHODS:
            Q = np.zeros((len(O), K))
            for g in np.unique(fold):
                tr, te = lab & (fold != g), fold == g; Q[te] = Cal(m).fit(L[tr], y[tr])(L[te])
            r = metrics(Q, ptb, y, lab); rows.append(dict(model=t, khoi=m, **r))
            print(f"   {t} {m:8s}: AP8 {r['AP8']:.4f} | ASCUS {r['AP_ASCUS']:.4f} ASCH {r['AP_ASCH']:.4f} | NLL {r['NLL']:.3f} ECE {r['ECE']:.3f} F1 {r['macroF1']:.3f}", flush=True)
            full[(t, m)] = Cal(m).fit(L[lab], y[lab])
    T = pd.DataFrame(rows); T.to_csv(WORK / "stage4" / "dircal_cv.csv", index=False, float_format="%.5f")
    print("\n== CV 5 fold OOF train (AP mức nút q(c)·p_tb, mọi nút; không det)\n" + T[["model", "khoi", "AP8"] + [f"AP_{c}" for c in CLASSES] + ["NLL", "ECE", "macroF1", "acc"]].round(4).to_string(index=False), flush=True)
    print("\n== Recall argmax từng lớp (tế bào có nhãn)\n" + T[["model", "khoi"] + [f"R_{c}" for c in CLASSES]].round(3).to_string(index=False), flush=True)
    W = full[("v6", "dir")]._unpack(full[("v6", "dir")].th)[0]
    print("\n== Ma trận W của Dirichlet calibration trên v6 (hàng = lớp ra, cột = log p lớp vào; ngoài đường chéo ≠ 0 = chuyển xác suất)\n"
          + pd.DataFrame(W, CLASSES, CLASSES).round(2).to_string(), flush=True)
    for t, n in BASES.items():                                              # ghi pred cho t51
        fp = WORK / "stage4" / f"pred_{n}.csv"
        if not fp.exists():
            print(f"[cal] thiếu {fp.name}", flush=True); continue
        d = pd.read_csv(fp); Lg = d[[f"logit_{c}" for c in range(K)]].to_numpy(); P = softmax(Lg)
        for m in ("vector", "dir", "dir_ord"):
            q = d.copy(); q[[f"logit_{c}" for c in range(K)]] = logp(full[(t, m)](logp(P))); name = f"{n}_cal_{m}"
            q.to_csv(WORK / "stage4" / f"pred_{name}.csv", index=False, float_format="%.6f"); print(f"   -> pred_{name}.csv", flush=True)
    print("=== DONE", flush=True)


if __name__ == "__main__":
    main()
