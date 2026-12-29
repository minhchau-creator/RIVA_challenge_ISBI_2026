"""T160 · phép thử RẺ (không train) trước khi đầu tư GPU: Co-DETR làm GỐC + "ý kiến" của bộ phân loại ĐÃ HỌC TRÊN 100 SLIDE TRAIN, MỘT trọng số w.
  logit s′_c = logit s_c + w · (log q_c − TB_c log q_c),   q = p(c | tb) của nguồn (v5 UNI2-h LoRA; head thầy T156h nếu có file pred)
  w = 0 ⇒ đúng D_keep. Chỉ 1 tham số -> chọn trên val ít rủi ro; kiểm thêm bootstrap THEO SLIDE (11 slide val) cho w tốt nhất.
Sau T159 (học Δ trên val = 11 slide: fold theo slide .187 < D .2447, final 0.147): nếu w tốt nhất cũng không hơn D -> hướng "ghép ý kiến" chết, khỏi tốn GPU.
Chạy:  python -u src/experiments/t160_fuse.py
"""
# THƯ VIỆN
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_S = Path(__file__).resolve().parents[1]
for _p in (_S, _S / "stage3", _S / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from config import WORK, OUT, ANN_DIR, images_of, slide_of   # noqa: E402
from metric import official_map   # noqa: E402
from submission import make_rows   # noqa: E402
from stage3.logit_fusion import codetr_class_scores as q_raw   # noqa: E402
from stage2.stage_2a_uni2h_lora.prediction_files import aligned, norm_logp   # noqa: E402

SRCS = {"v5": "MS_bgT1", "head_mrel_r_vk": "ADV_h_mrel_r_vk_ms_bgT1", "head_r_vk": "ADV_h_r_vk_ms_bgT1"}
WS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
COLS = ["image_filename", "x", "y", "width", "height", "conf", "class"]


# Đổi sang logit.
def lgt(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p) - np.log1p(-p)


# Thử nhiều giá trị w trên val rồi kiểm lại bằng bootstrap theo slide.
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", nargs="*", default=[], help="tên=pred, vd v5f0=MS_bgT1_f0 v5sf0=MS_V5ST1_f0 (mặc định: SRCS)")
    ap.add_argument("--nboot", type=int, default=100)
    ap.add_argument("--w_fixed", type=float, default=None, help="T162: so mọi nguồn ở CÙNG w (không chọn w theo từng nguồn)")
    ap.add_argument("--ref", default=None, help="T162: tên nguồn làm mốc cho bootstrap theo slide (mặc định: D, w = 0)"); a = ap.parse_args()
    srcs = dict(x.split("=", 1) for x in a.src) if a.src else SRCS
    K = pd.read_csv(WORK / "t76" / "ms_bgT1" / "keepers.csv"); Ke = K[K.split != "train"].reset_index(drop=True); splits = sorted(Ke.split.unique())
    Ls = lgt(q_raw(Ke, pd.read_csv(WORK / "raw_top1cls.csv")))
    val = (Ke.split == "val").to_numpy(); fin = Ke.image_filename.isin(set(images_of("final"))).to_numpy() & ~val
    gt = pd.read_csv(ANN_DIR / "val.csv")[COLS[:5] + ["class"]]; gt = gt[gt.image_filename.isin(set(Ke.image_filename[val]))]
    rows = lambda m, L: make_rows(Ke[m].reset_index(drop=True).assign(det_score=1.0), 1 / (1 + np.exp(-L[m])), 8, 1.0, 100, 0.0, 8)
    mp = lambda df, g: official_map(df[COLS], g)["map"]
    slides = sorted({slide_of(n) for n in Ke.image_filename[val]})

    import time
    rng0 = np.random.default_rng(0); picks = [rng0.choice(slides, len(slides)) for _ in range(a.nboot)]   # cùng chuỗi lấy mẫu như bản cũ (seed 0)
    slg = gt.image_filename.map(slide_of)
    G = [pd.concat([gt[slg == s].assign(image_filename=lambda t, k=k: t.image_filename + f"#{k}") for k, s in enumerate(p)]) for p in picks]

    def series(r, tag):
        """mAP của r trên từng lần lấy lại slide (bootstrap theo slide, có hoàn lại, đổi tên ảnh trùng)."""
        sl = r.image_filename.map(slide_of); out = []; t0 = time.time()
        for i, p in enumerate(picks):
            out.append(mp(pd.concat([r[sl == s].assign(image_filename=lambda t, k=k: t.image_filename + f"#{k}") for k, s in enumerate(p)]), G[i]))
            if (i + 1) % 50 == 0 or i + 1 == len(picks):
                print(f"      .. bootstrap {tag}: {i + 1}/{len(picks)} ({time.time() - t0:.0f}s)", flush=True)
        return np.array(out)

    r0 = rows(val, Ls); m0 = mp(r0, gt); print(f"[t160] val {val.sum()} nút / {len(slides)} slide | final {fin.sum()} nút | mốc D_keep (w = 0) val {m0:.4f}", flush=True)
    b0 = series(r0, "D"); refrows = None; bref = None
    if a.ref:
        lq_ref = norm_logp(aligned(srcs[a.ref], Ke, splits)); lq_ref = lq_ref - lq_ref.mean(1, keepdims=True)
        refrows = rows(val, Ls + (a.w_fixed if a.w_fixed is not None else 0.2) * lq_ref)
        print(f"   mốc bootstrap = {a.ref} (w {a.w_fixed if a.w_fixed is not None else 0.2:g}) val {mp(refrows, gt):.4f}", flush=True)
        bref = series(refrows, a.ref)
    for nm, pred in srcs.items():
        if not (WORK / "stage4" / f"pred_{pred}.csv").exists():
            print(f"   {nm}: KHÔNG có pred_{pred}.csv, bỏ qua", flush=True); continue
        lq = norm_logp(aligned(pred, Ke, splits)); lq = lq - lq.mean(1, keepdims=True)
        res = {w: mp(rows(val, Ls + w * lq), gt) for w in WS}
        print(f"   {nm:15s}: " + " | ".join(f"w {w:g}: {v:.4f}" for w, v in res.items()), flush=True)
        wb = a.w_fixed if a.w_fixed is not None else max((w for w in WS if w > 0), key=res.get)
        if wb not in res:
            res[wb] = mp(rows(val, Ls + wb * lq), gt)
        b1 = bref if (nm == a.ref and bref is not None and wb == (a.w_fixed if a.w_fixed is not None else 0.2)) else series(rows(val, Ls + wb * lq), nm)
        dm, pw = (b1 - b0).mean(), (b1 - b0 > 0).mean()
        print(f"      w {'cố định' if a.w_fixed is not None else 'tốt nhất'} {wb:g}: {res[wb]:.4f} ({res[wb] - m0:+.4f}) | bootstrap theo slide ({a.nboot} lần): chênh TB {dm:+.4f}, hơn D ở {pw:.0%} số lần", flush=True)
        if refrows is not None and nm != a.ref:
            dr, pr = (b1 - bref).mean(), (b1 - bref > 0).mean()
            print(f"      so với {a.ref}: chênh TB {dr:+.4f}, hơn ở {pr:.0%} số lần", flush=True)
        for w in dict.fromkeys([wb, 0.3]):
            sub = rows(fin, Ls + w * lq); sub.insert(0, "id", np.arange(len(sub))); d = OUT / f"t160_{nm}_w{w:g}"; d.mkdir(parents=True, exist_ok=True)
            sub.to_csv(d / "results_final.csv", index=False); print(f"      -> {d / 'results_final.csv'} ({sub.image_filename.nunique()} ảnh, val {res[w]:.4f})", flush=True)
    print("=== DONE t160", flush=True)


if __name__ == "__main__":
    main()
