"""T124 · KIỂM TRA CÁC NÚM VẶN D (CPU, ~15–25 phút) trên nền v8 (gộp 20 px, τ=1, α ENDO/INFL .5 LSIL/NILM .75 cao độ 1.25, γ HSIL/ASCH 2.5; val .2287, final .17762).
D1  chuẩn hoá điểm det THEO ẢNH trước khi vào conf = det'^α · p(c) · p_tb^γ:
      raw (như v8) · med: det / trung vị det của ảnh · q75: det / phân vị 75 · max: det / max · rank: phân vị thứ hạng trong ảnh
      (thử với α của v8 và với α chung 1.25) — v8 thắng nhờ xếp hạng CHÉO ẢNH -> chuẩn hoá theo ảnh đánh thẳng vào nguyên nhân.
D2  quét CHUNG (α_c, γ_c) cho từng lớp (các lớp khác giữ v8), rồi ghép giá trị tốt nhất mỗi lớp (chỉ nhận nếu lớp đó tăng >= .0005).
Mọi cấu hình tốt -> kiểm chứng JACKKNIFE bỏ từng slide + BOOTSTRAP theo slide (mAP toàn cục như Kaggle), giống T120.
Chạy:  python -u src/ablation_study/t124_dknobs.py [--preds MS_bg_t90_flat_allR_cw0] [--boot 30]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ANN_DIR, CLASSES, slide_of   # noqa: E402
from t51_submit import load_probs, adjust, class_prior, merge_groups, make_rows, official_map   # noqa: E402

N = len(CLASSES); C = {c: i for i, c in enumerate(CLASSES)}
V8_A = {"ENDO": 0.5, "INFL": 0.5, "LSIL": 0.75, "NILM": 0.75}; V8_G = {"HSIL": 2.5, "ASCH": 2.5}


def vec(base, over):
    v = np.full(N, float(base))
    for c, x in over.items():
        v[C[c]] = x
    return v


def norm_det(b, mode):
    d = np.clip(b.det_score.to_numpy(np.float64), 1e-6, 1); g = b.image_filename.to_numpy()
    if mode == "raw":
        return d
    s = pd.Series(d)
    if mode == "rank":
        return s.groupby(g).rank(pct=True).to_numpy()
    ref = {"med": s.groupby(g).transform("median"), "q75": s.groupby(g).transform(lambda x: x.quantile(.75)), "max": s.groupby(g).transform("max")}[mode].to_numpy()
    return np.clip(d / np.clip(ref, 1e-6, None), 1e-6, None)


def main(a):
    base, P = load_probs([a.preds]); P = adjust(P, 1.0, 0.0, None, class_prior()); v = (base.split == "val").to_numpy(); b0, P0 = base[v].reset_index(drop=True), P[v]
    keep, M = merge_groups(b0, 20.0, "mix"); bm, Pm = b0.iloc[keep].reset_index(drop=True), M @ P0
    gts = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]; sl = gts.image_filename.map(slide_of)
    slides = [s for s, n in sl.value_counts().items() if n >= 20]

    def rows(mode="raw", A=None, G=None, a0=1.25):
        b = bm.copy(); b["det_score"] = norm_det(bm, mode)
        return make_rows(b, Pm, 8, vec(a0, V8_A if A is None else A), 100.0, vec(1.0, V8_G if G is None else G), 8.0)

    def m(df):
        return official_map(df, gts)["map"]
    cfgs = {}
    base_rows = rows(); v8 = m(base_rows); cfgs["v8"] = base_rows
    print(f"[t124] v8 (gốc): val {v8:.4f}", flush=True)
    # ---- D1
    print("\n== D1: chuẩn hoá det theo ảnh", flush=True); d1 = {}
    for mode in ("raw", "med", "q75", "max", "rank"):
        for an, A, a0 in (("α v8", None, 1.25), ("α chung 1.25", {}, 1.25), ("α chung 1.0", {}, 1.0)):
            r = rows(mode, A, None, a0); s = m(r); d1[(mode, an)] = s; print(f"   det {mode:4s} | {an:13s}: {s:.4f} ({s - v8:+.4f})", flush=True)
            if s > v8 + 0.001:
                cfgs[f"D1 {mode} {an}"] = r
    # ---- D2
    print("\n== D2: quét chung (α_c, γ_c) từng lớp (lớp khác giữ v8)", flush=True); best = {}
    AL, GA = (0.5, 0.75, 1.0, 1.25, 1.75), (0.5, 1.0, 1.5, 2.5, 4.0)
    for c in CLASSES:
        tab = pd.DataFrame(index=AL, columns=GA, dtype=float)
        for al in AL:
            for ga in GA:
                A = {**V8_A, c: al}; G = {**V8_G, c: ga}; tab.loc[al, ga] = m(rows("raw", A, G))
        i, j = np.unravel_index(np.nanargmax(tab.to_numpy(float)), tab.shape); bv = tab.iloc[i, j]
        cur = tab.loc[V8_A.get(c, 1.25), V8_G.get(c, 1.0)] if V8_A.get(c, 1.25) in AL and V8_G.get(c, 1.0) in GA else v8
        print(f"   {c:5s}: tốt nhất α {AL[i]}, γ {GA[j]} -> {bv:.4f} ({bv - v8:+.4f}) | lưới (hàng α, cột γ):\n" + (tab - v8).round(4).to_string(), flush=True)
        if bv - cur >= 0.0005:
            best[c] = (AL[i], GA[j])
    if best:
        A = {**V8_A, **{c: x[0] for c, x in best.items()}}; G = {**V8_G, **{c: x[1] for c, x in best.items()}}; r = rows("raw", A, G); s = m(r)
        print(f"\n   D2 ghép {best}: val {s:.4f} ({s - v8:+.4f})", flush=True); cfgs["D2 ghép"] = r
        bd1 = max(d1, key=d1.get)
        if bd1[0] != "raw":
            r = rows(bd1[0], A if bd1[1] == "α v8" else {}, G, 1.0 if bd1[1].endswith("1.0") else 1.25); s = m(r)
            print(f"   D1 {bd1} + D2: val {s:.4f} ({s - v8:+.4f})", flush=True); cfgs["D1+D2"] = r
    # ---- kiểm chứng
    rsl = {k: df.image_filename.map(slide_of) for k, df in cfgs.items()}; J = {}
    for s_ in slides:
        r = {k: official_map(df[rsl[k] != s_], gts[sl != s_])["map"] for k, df in cfgs.items()}; J[f"bỏ {s_}"] = {k: r[k] - r["v8"] for k in r if k != "v8"}
    J = pd.DataFrame(J).T
    rng = np.random.default_rng(0); B = {k: [] for k in cfgs if k != "v8"}; allsl = np.array(slides)
    for t in range(a.boot):
        cnt = pd.Series(rng.choice(allsl, len(allsl), replace=True)).value_counts()

        def sub(df, slc):
            return pd.concat([df[slc == s_].assign(image_filename=lambda x, j=j: x.image_filename + f"#{j}") for s_, k in cnt.items() for j in range(k)], ignore_index=True)
        g_ = sub(gts, sl); b_ = official_map(sub(cfgs["v8"], rsl["v8"]), g_)["map"]
        for k in B:
            B[k].append(official_map(sub(cfgs[k], rsl[k]), g_)["map"] - b_)
    pd.set_option("display.width", 250)
    if len(J.columns):
        out = pd.DataFrame({k: dict(val=official_map(cfgs[k], gts)["map"], d_val=official_map(cfgs[k], gts)["map"] - v8, jk_duong=int((J[k] > 0).sum()), jk_min=J[k].min(),
                                    bs_p_tang=np.mean(np.array(B[k]) > 0), bs_tb=np.mean(B[k]), bs_p5=np.quantile(B[k], .05)) for k in J.columns}).T
        print(f"\n== KIỂM CHỨNG so với v8 (jackknife {len(slides)} slide, bootstrap {a.boot} lần). Quy tắc nộp: jk_duong >= {len(slides) - 1}, bs_p_tang >= .85\n" + out.round(4).to_string(), flush=True)
    else:
        print("\nKhông cấu hình nào hơn v8 > .001 -> không cần kiểm chứng", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--preds", default="MS_bg_t90_flat_allR_cw0"); ap.add_argument("--boot", type=int, default=30)
    main(ap.parse_args())
