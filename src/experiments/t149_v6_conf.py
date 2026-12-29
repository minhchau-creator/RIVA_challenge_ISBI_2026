"""T149 · ĐỔI CÔNG THỨC CONF của v6 (lớp vẫn 100 % từ v6 của mình, KHÔNG dùng lớp của detector).
Bằng chứng (T147 / T148, final): cùng thông tin lớp của detector top1, điểm THÔ độc lập từng lớp = 0.209, còn dạng hiện tại của pipeline
  conf = det^α · p_c(chuẩn hoá, tổng 1) · p_tb^γ = 0.134 -> công thức conf tự nó làm mất điểm, nặng nhất ở các giả thuyết lớp THỨ 2, 3 ... của
  một tế bào (softmax ép chúng rất nhỏ, sigmoid độc lập thì không). Thử biến đổi p_c TRƯỚC khi nhân det (sau gộp 16 px, như t51):
    pow_β   : p_c^β, β < 1 nâng giả thuyết phụ (β = 1 = như cũ)
    maxnorm : p_c / max_k p_k  (lớp top của tế bào nhận trọn det như sigmoid; lớp phụ theo tỉ lệ với lớp top)
  quét α (mũ det), γ (mũ p_tb), τ (chỉnh logit theo tần suất lớp, Menon) trên VAL; ghi file nộp cho vài cấu hình CỐ ĐỊNH (val không đáng tin).
Hai nền: v6 (MS_bgT1_t90_flat_allR_lgbmT1_mean, nộp cũ 0.19125) và v6 + T134 objg (nộp cũ 0.19864).
Chạy:  python -u src/experiments/t149_v6_conf.py
"""
import itertools
import sys
import time
from pathlib import Path

import os
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage3"))
from config import OUT, ANN_DIR, images_of   # noqa: E402
from t51_submit import official_map, load_probs, make_rows, merge_groups, adjust, class_prior   # noqa: E402

V6 = os.environ.get("V6_PRED", "MS_bgT1_t90_flat_allR_lgbmT1_mean")   # v5': V6_PRED=MS_v5s_t90_flat_allR_lgbmS_mean
BASES = {"v6": (V6, dict(alpha=1.25, gamma=1.0, tau=1.0)), "v6objg": (V6 + os.environ.get("OBJ_SUFFIX", "_objg"), dict(alpha=1.25, gamma=0.5, tau=1.0))}   # cấu hình đã nộp
TRANS = ["pow1", "pow0.75", "pow0.5", "pow0.35", "maxnorm"]


def trans(P, t):
    if t == "maxnorm":
        return P / np.clip(P.max(1, keepdims=True), 1e-12, None)
    if t.startswith("mn"):                                                  # T150: (p_c / p_top)^β
        return (P / np.clip(P.max(1, keepdims=True), 1e-12, None)) ** float(t[2:])
    return P ** float(t[3:])


def write_only(specs):
    """T150: chỉ ghi file nộp cho các cấu hình cố định base:trans:α:γ:τ:topk (không quét)."""
    t0 = time.time(); prior = class_prior(); gt = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]
    names = set(images_of("final")); cache = {}
    for sp_ in specs:
        bname, t, al, gm, tau, k = sp_.split(":"); al, gm, tau, k = float(al), float(gm), float(tau), int(k)
        if bname not in cache:
            base, P = load_probs([BASES[bname][0]]); parts = {}
            for sp in ("val", "test"):
                m = (base.split == sp).to_numpy(); b = base[m].reset_index(drop=True); keep, M = merge_groups(b, 16)
                parts[sp] = (b.iloc[keep].reset_index(drop=True), M, P[m])
            cache[bname] = parts
        parts = cache[bname]
        mk = lambda sp: make_rows(parts[sp][0], trans(parts[sp][1] @ adjust(parts[sp][2], tau, prior=prior), t), k, al, 100, gm, 8)
        v = mk("val"); gtv = gt[gt.image_filename.isin(set(parts["val"][0].image_filename))]; mv = official_map(v, gtv)["map"]
        tag = os.environ.get("T150_PREFIX", "t150") + f"_{bname}_{t}_a{al}_g{gm}_t{tau}_k{k}"; d = OUT / tag; d.mkdir(parents=True, exist_ok=True)
        sub = mk("test"); sub = sub[sub.image_filename.isin(names)].reset_index(drop=True); sub.insert(0, "id", np.arange(len(sub)))
        sub.to_csv(d / "results_final.csv", index=False)
        print(f"-> {tag}  val {mv:.4f}  ({len(sub)} dòng, {(time.time() - t0) / 60:.1f} phút)", flush=True)
    print("=== DONE t150", flush=True)


def main():
    t0 = time.time(); prior = class_prior(); gt = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]
    names = set(images_of("final")); out_rows = []
    for bname, (pred, ref) in BASES.items():
        base, P = load_probs([pred]); parts = {}
        for sp in ("val", "test"):
            k = (base.split == sp).to_numpy(); b = base[k].reset_index(drop=True); keep, M = merge_groups(b, 16)
            parts[sp] = (b.iloc[keep].reset_index(drop=True), M, P[k])
        gtv = gt[gt.image_filename.isin(set(parts["val"][0].image_filename))]

        def rows(sp, t, al, gm, tau):
            b, M, p = parts[sp]; return make_rows(b, trans(M @ adjust(p, tau, prior=prior), t), 8, al, 100, gm, 8)
        res = {}
        for t, al, gm, tau in itertools.product(TRANS, (1.0, 1.25, 1.5), (0.0, 0.5, 1.0), (0.0, 1.0)):
            res[(t, al, gm, tau)] = official_map(rows("val", t, al, gm, tau), gtv)["map"]
        R = pd.Series(res).rename("val").reset_index(); R.columns = ["trans", "alpha", "gamma", "tau", "val"]
        ref_key = ("pow1", ref["alpha"], ref["gamma"], ref["tau"])
        print(f"\n=== {bname}: cấu hình đã nộp {ref_key} val {res[ref_key]:.4f}   ({(time.time() - t0) / 60:.1f} phút)", flush=True)
        print("tốt nhất theo từng phép biến đổi (val):")
        print(R.loc[R.groupby("trans")["val"].idxmax()].set_index("trans").reindex(TRANS).round(4).to_string(), flush=True)
        print("giữ α γ τ của bản đã nộp, chỉ đổi phép biến đổi:")
        print(" | ".join(f"{t} {res[(t, ref['alpha'], ref['gamma'], ref['tau'])]:.4f}" for t in TRANS), flush=True)
        best = R.loc[R.val.idxmax()]
        cands = {f"{bname}_maxnorm_ref": ("maxnorm", ref["alpha"], ref["gamma"], ref["tau"]),
                 f"{bname}_pow0.5_ref": ("pow0.5", ref["alpha"], ref["gamma"], ref["tau"]),
                 f"{bname}_bestval": (best.trans, best.alpha, best.gamma, best.tau)}
        for tag, cfg in cands.items():
            d = OUT / f"t149_{tag}"; d.mkdir(parents=True, exist_ok=True)
            sub = rows("test", *cfg); sub = sub[sub.image_filename.isin(names)].reset_index(drop=True); sub.insert(0, "id", np.arange(len(sub)))
            sub.to_csv(d / "results_final.csv", index=False)
            out_rows.append(dict(file=f"t149_{tag}", cfg=cfg, val=res[cfg]))
            print(f"-> {d / 'results_final.csv'}  cfg {cfg}  val {res[cfg]:.4f}", flush=True)
    print("\n=== FILE NỘP")
    print(pd.DataFrame(out_rows).to_string(index=False))
    print(f"=== DONE t149 ({(time.time() - t0) / 60:.1f} phút)", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--write":
        write_only(sys.argv[2:])
    else:
        main()
