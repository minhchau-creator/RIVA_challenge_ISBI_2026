"""T126 · MỖI THÀNH PHẦN ĐÓNG GÓP BAO NHIÊU mAP, VÌ SAO HƠN MÔ HÌNH GỐC CỦA ĐỘI KONG (CPU, ~3–5 phút, val).
Các cấu hình (cùng bộ chấm, box 100):
  K   Center-DETR GỐC của đội Kong: box + LỚP + điểm của chính Co-DINO (như bài nộp của họ, tối đa 100 / lớp / ảnh)
  R5  RT-DETR + v5                        · R6  RT-DETR + v5 -> v6              · R8  R6 + hậu xử lý v8
  C5  Co-DETR (điểm) + v5                 · C6  Co-DETR + v5 -> v6  (BẢN NỘP 0.18623)
  C6 bỏ từng mảnh hậu xử lý: det = 1 (bỏ điểm det) · p_tb = 1 (γ = 0) · τ = 0 · không gộp trùng · top-1 thay top-8
Bảng: mAP, mAP50, mAP75, phần đóng góp (Δ), AP từng lớp K vs C6 (vì sao hơn đội Kong).
LƯU Ý: Co-DETR có thể đã train trên val -> K và mọi bản C* đều có thể bị thổi phồng trên val; so sánh K vs C6 vẫn công bằng (cùng detector).
Chạy:  python -u src/ablation_study/t126_contrib.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ANN_DIR, CLASSES, ROOT   # noqa: E402
from t51_submit import load_probs, adjust, class_prior, merge_groups, make_rows, official_map   # noqa: E402
from t92_class_ap import class_ap   # noqa: E402

N = len(CLASSES)
V8A = {"ENDO": 0.5, "INFL": 0.5, "LSIL": 0.75, "NILM": 0.75}; V8G = {"HSIL": 2.5, "ASCH": 2.5}


def vec(base, over):
    v = np.full(N, float(base))
    for c, x in over.items():
        v[CLASSES.index(c)] = x
    return v


def rows_of(pred, tau=1.0, merge=16.0, alpha=None, gamma=None, topk=8, det1=False):
    b, P = load_probs([pred]); P = adjust(P, tau, 0.0, None, class_prior()); v = (b.split == "val").to_numpy(); b, P = b[v].reset_index(drop=True), P[v]
    if det1:
        b = b.copy(); b["det_score"] = 1.0
    if merge:
        k, M = merge_groups(b, merge, "mix"); b, P = b.iloc[k].reset_index(drop=True), M @ P
    return make_rows(b, P, topk, vec(1.25, {}) if alpha is None else alpha, 100.0, vec(1.0, {}) if gamma is None else gamma, 8.0)


def main():
    gts = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]
    k = pd.read_csv(ROOT / "logs" / "codetr_raw_val.csv"); k = k[k["class"] < N]
    k = k.sort_values("conf", ascending=False).groupby(["image_filename", "class"]).head(100)
    K = pd.DataFrame(dict(image_filename=k.image_filename, x=k.x, y=k.y, width=100.0, height=100.0, conf=k.conf, **{"class": k["class"].astype(int)}))
    R, C = "MS_bg", "MS_bgC"
    cfgs = {
        "K   Center-DETR gốc (đội Kong)": lambda: K,
        "R5  RT-DETR + v5": lambda: rows_of(R),
        "R6  RT-DETR + v5 -> v6": lambda: rows_of(f"{R}_t90_flat_allR_cw0"),
        "R8  R6 + hậu xử lý v8": lambda: rows_of(f"{R}_t90_flat_allR_cw0", merge=20, alpha=vec(1.25, V8A), gamma=vec(1.0, V8G)),
        "C5  Co-DETR + v5": lambda: rows_of(C),
        "C6  Co-DETR + v5 -> v6 (NỘP)": lambda: rows_of(f"{C}_t90_flat_allR_cw0"),
        "C6  bỏ điểm det (det = 1)": lambda: rows_of(f"{C}_t90_flat_allR_cw0", det1=True),
        "C6  bỏ p_tb (γ = 0)": lambda: rows_of(f"{C}_t90_flat_allR_cw0", gamma=vec(0.0, {})),
        "C6  bỏ chỉnh logit (τ = 0)": lambda: rows_of(f"{C}_t90_flat_allR_cw0", tau=0.0),
        "C6  bỏ gộp trùng": lambda: rows_of(f"{C}_t90_flat_allR_cw0", merge=0),
        "C6  top-1 thay top-8": lambda: rows_of(f"{C}_t90_flat_allR_cw0", topk=1),
    }
    res, aps = {}, {}
    for nm, f in cfgs.items():
        try:
            df = f(); r = official_map(df, gts); res[nm] = r
            if nm[:2] in ("K ", "R5", "R6", "C5", "C6") and "bỏ" not in nm and "top-1" not in nm:
                aps[nm.split()[0]] = {c: (v if v >= 0 else np.nan) for c, v in class_ap(df, gts).items()}
            print(f"[t126] {nm:34s} mAP {r['map']:.4f} | mAP50 {r['map_50']:.4f} | mAP75 {r['map_75']:.4f}", flush=True)
        except Exception as e:
            print(f"[t126] {nm}: LỖI {e}", flush=True)
    m = {k_: v["map"] for k_, v in res.items()}; g = lambda s: next((v for k_, v in m.items() if k_.startswith(s)), np.nan)
    print("\n== PHẦN ĐÓNG GÓP (mAP val)", flush=True)
    for lab, a, b in (("detector Co-DETR thay RT-DETR (cùng v5)", "C5", "R5"), ("detector Co-DETR thay RT-DETR (cùng v5 -> v6)", "C6  Co", "R6"),
                      ("head cây v6 trên nút RT-DETR", "R6", "R5"), ("head cây v6 trên nút Co-DETR", "C6  Co", "C5"),
                      ("phân loại của dự án so với phân loại của Co-DINO (cùng detector)", "C6  Co", "K "), ("hậu xử lý v8 thay v6 (RT-DETR)", "R8", "R6")):
        print(f"   {lab:62s} {g(a) - g(b):+.4f}", flush=True)
    base = g("C6  Co")
    for k_ in m:
        if "bỏ" in k_ or "top-1" in k_:
            print(f"   C6 -> {k_[4:]:56s} {m[k_] - base:+.4f}  (âm = mảnh đó đang GIÚP bao nhiêu)", flush=True)
    A = pd.DataFrame(aps).reindex(CLASSES); A.loc["mAP"] = A.mean()
    if "K" in A and "C6" in A:
        A["C6 − K"] = A["C6"] - A["K"]
    pd.set_option("display.width", 200)
    print("\n== AP TỪNG LỚP (val): vì sao hơn đội Kong (K = phân loại của Co-DINO; C6 = phân loại của dự án trên cùng điểm Co-DETR)\n" + A.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
