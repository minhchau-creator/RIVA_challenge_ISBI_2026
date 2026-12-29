"""T120 · KIỂM TRA ĐỘ BỀN THEO SLIDE cho các cài đặt hậu xử lý chọn trên val (M3: α / γ riêng theo lớp). CPU, ~5 phút.
α (số mũ det) KHÔNG kiểm chứng được bằng CV trên train (detector in-sample trên ảnh train -> phân bố det khác), nên kiểm tra trên val THEO TỪNG SLIDE:
cài đặt bền = tăng mAP ở đa số slide (không chỉ nhờ 1–2 slide). In mAP toàn val + mAP từng slide (11 slide) của mỗi cấu hình so với gốc.
Chạy:  python -u src/ablation_study/t120_slide_check.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ANN_DIR, CLASSES, slide_of   # noqa: E402
from t51_submit import load_probs, adjust, class_prior, merge_groups, make_rows, official_map   # noqa: E402

N = len(CLASSES)
CFGS = {  # tên: (α riêng {lớp: α}, γ riêng {lớp: γ})
    "goc": ({}, {}),
    "aENDO.5": ({"ENDO": 0.5}, {}),
    "aENDO.75": ({"ENDO": 0.75}, {}),
    "aINFL.5": ({"INFL": 0.5}, {}),
    "aENDO.5+aINFL.5": ({"ENDO": 0.5, "INFL": 0.5}, {}),
    "gHSIL2.5+gASCH2.5": ({}, {"HSIL": 2.5, "ASCH": 2.5}),
    "aENDO.5+aINFL.5+gHSIL,ASCH2.5": ({"ENDO": 0.5, "INFL": 0.5}, {"HSIL": 2.5, "ASCH": 2.5}),
    "tatca(+aLSIL.75,aNILM.75)": ({"ENDO": 0.5, "INFL": 0.5, "LSIL": 0.75, "NILM": 0.75}, {"HSIL": 2.5, "ASCH": 2.5}),
    "gSCC.5(rủi ro)": ({}, {"SCC": 0.5}),
}


def main(a):
    base, P = load_probs([a.preds]); P = adjust(P, 1.0, 0.0, None, class_prior()); v = (base.split == "val").to_numpy(); b0, P0 = base[v].reset_index(drop=True), P[v]
    keep, M = merge_groups(b0, a.merge_px, "mix"); bm, Pm = b0.iloc[keep].reset_index(drop=True), M @ P0
    gts = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]; sl = gts.image_filename.map(slide_of)
    slides = [s for s, n in sl.value_counts().items() if n >= 20]; res = {}
    for nm, (al, gm) in CFGS.items():
        av = np.full(N, a.alpha); gv = np.full(N, 1.0)
        for c, x in al.items():
            av[CLASSES.index(c)] = x
        for c, x in gm.items():
            gv[CLASSES.index(c)] = x
        df = make_rows(bm, Pm, 8, av, 100.0, gv, 8.0); r = {"TOÀN VAL": official_map(df, gts)["map"]}
        for s in slides:
            ims = set(gts.image_filename[sl == s]); r[s] = official_map(df[df.image_filename.isin(ims)], gts[gts.image_filename.isin(ims)])["map"]
        res[nm] = r; print(f"[t120] {nm}: val {r['TOÀN VAL']:.4f}", flush=True)
    R = pd.DataFrame(res); D = R.sub(R["goc"], axis=0).drop(columns="goc")
    pos = (D.drop(index="TOÀN VAL") > 0.0005).sum(); neg = (D.drop(index="TOÀN VAL") < -0.0005).sum()
    pd.set_option("display.width", 260)
    print("\nmAP gốc theo slide + THAY ĐỔI của từng cấu hình:\n" + pd.concat([R[["goc"]], D], axis=1).round(4).to_string(), flush=True)
    print("\nsố slide tăng (> +.0005) / giảm (< −.0005):\n" + pd.DataFrame(dict(tang=pos, giam=neg)).to_string(), flush=True)
    # mAP TOÀN CỤC (xếp hạng chéo ảnh như Kaggle) khi BỎ TỪNG slide (jackknife) + bootstrap theo slide
    rows_cfg = {}
    for nm, (al, gm) in CFGS.items():
        av = np.full(N, a.alpha); gv = np.full(N, 1.0)
        for c, x in al.items():
            av[CLASSES.index(c)] = x
        for c, x in gm.items():
            gv[CLASSES.index(c)] = x
        rows_cfg[nm] = make_rows(bm, Pm, 8, av, 100.0, gv, 8.0)
    rsl = {nm: df.image_filename.map(slide_of) for nm, df in rows_cfg.items()}; J = {}
    for s in slides:
        r = {nm: official_map(df[rsl[nm] != s], gts[sl != s])["map"] for nm, df in rows_cfg.items()}; J[f"bỏ {s}"] = {nm: r[nm] - r["goc"] for nm in r if nm != "goc"}
        print(f"[t120] jackknife bỏ {s} xong", flush=True)
    J = pd.DataFrame(J).T
    print("\nJACKKNIFE: thay đổi mAP TOÀN CỤC khi bỏ từng slide (bền = dương ở mọi dòng):\n" + J.round(4).to_string(), flush=True)
    print("\nsố lần bỏ-1-slide vẫn tăng / min:\n" + pd.DataFrame(dict(duong=(J > 0).sum(), min=J.min(), tb=J.mean())).round(4).to_string(), flush=True)
    rng = np.random.default_rng(0); B = {nm: [] for nm in CFGS if nm != "goc"}; allsl = np.array(slides)
    for t in range(a.boot):
        pick = rng.choice(allsl, len(allsl), replace=True); cnt = pd.Series(pick).value_counts()
        def sub(df, g, slc):                                       # nhân bản slide được bốc nhiều lần bằng cách đổi tên ảnh
            parts = []
            for s_, k in cnt.items():
                for j in range(k):
                    x = df[slc == s_].copy(); x["image_filename"] = x.image_filename + f"#{j}"; parts.append(x)
            return pd.concat(parts, ignore_index=True)
        g_ = sub(gts, None, sl); base_m = official_map(sub(rows_cfg["goc"], None, rsl["goc"]), g_)["map"]
        for nm in B:
            B[nm].append(official_map(sub(rows_cfg[nm], None, rsl[nm]), g_)["map"] - base_m)
        print(f"[t120] bootstrap {t + 1}/{a.boot}", flush=True)
    Bt = pd.DataFrame({nm: dict(p_tang=np.mean(np.array(v) > 0), tb=np.mean(v), p5=np.quantile(v, .05), p95=np.quantile(v, .95)) for nm, v in B.items()}).T
    print(f"\nBOOTSTRAP theo slide ({a.boot} lần): xác suất tăng, trung bình, khoảng 90 %:\n" + Bt.round(4).to_string(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--preds", default="MS_bg_t90_flat_allR_cw0"); ap.add_argument("--merge_px", type=float, default=20.0)
    ap.add_argument("--alpha", type=float, default=1.25); ap.add_argument("--boot", type=int, default=30)
    main(ap.parse_args())
