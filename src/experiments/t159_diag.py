"""T159 chẩn đoán: OOF val .2764 nhưng final 0.14729 (D cùng nút 0.20919) -> head PHÁ thứ hạng trên ảnh final. Tìm vì sao (CPU, vài phút):
  1. số nút / ảnh: val vs final (nút test thuộc ảnh final)
  2. dịch chuyển đặc trưng từng khối: |TB final − TB val| / độ lệch chuẩn val, top cột lệch nhất
  3. 15 head đã lưu: |Δ|, % nút đổi lớp argmax, cổng mở, ĉ TB, Δ TB theo lớp — trên val vs final
  4. file nộp head vs file D (t148_D): số ảnh, số dòng, dòng / lớp, phân vị conf
Chạy:  python -u src/experiments/t159_diag.py --tag full
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

_S = Path(__file__).resolve().parents[1]
for _p in (_S, _S / "stage2", _S / "stage3", _S / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from config import OUT, WORK, CLASSES, images_of   # noqa: E402
from t159_codetr_refine import build, Refiner, infer, sig, BG, N_CLS   # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="full"); a = ap.parse_args()
    cks = sorted((WORK / "t76" / "ms_bgT1" / f"t159_{a.tag}").glob("s*_f*.pt"))
    ck0 = torch.load(cks[0], map_location="cpu", weights_only=False); args = SimpleNamespace(**ck0["args"])
    data = build(args); Ke = data["Ke"]; val = data["val"]; fin = Ke.image_filename.isin(set(images_of("final"))).to_numpy() & ~val
    print(f"\n[1] nút: val {val.sum()} / {Ke[val].image_filename.nunique()} ảnh = {val.sum() / Ke[val].image_filename.nunique():.0f} nút/ảnh | "
          f"final {fin.sum()} / {Ke[fin].image_filename.nunique()} ảnh = {fin.sum() / max(Ke[fin].image_filename.nunique(), 1):.0f} nút/ảnh | test không thuộc final {(~val & ~fin).sum()}", flush=True)
    print(f"    s_c: max lớp TB val {data['S'][val].max(1).mean():.3f} final {data['S'][fin].max(1).mean():.3f} | lớp argmax val {np.bincount(data['S'][val].argmax(1), minlength=8) / val.sum()} "
          f"\n                                                    final {np.bincount(data['S'][fin].argmax(1), minlength=8) / fin.sum()}", flush=True)
    print("\n[2] dịch chuyển đặc trưng (|TB final − TB val| / std val): TB khối | 5 cột lệch nhất", flush=True)
    for k in ("O", "Z", "X", "M", "NC", "C", "Ls"):
        A = data[k]; sd = A[val].std(0) + 1e-6; sh = np.abs(A[fin].mean(0) - A[val].mean(0)) / sd; o = np.argsort(-sh)[:5]
        print(f"    {k:3s} ({A.shape[1]:3d} cột): TB {sh.mean():.2f} | " + ", ".join(f"#{j} {sh[j]:.2f} (val {A[val, j].mean():+.2f} fin {A[fin, j].mean():+.2f})" for j in o), flush=True)
    print("\n[3] 15 head: val (mọi nút val) vs final", flush=True)
    dims = ck0["dims"]; vi, fi = np.flatnonzero(val), np.flatnonzero(fin); R = {"val": [], "fin": []}
    for p in cks:
        ck = torch.load(p, map_location="cpu", weights_only=False); m = Refiner(**dims, d=args.d, drop=args.drop, clip=args.clip); m.load_state_dict(ck["state"])
        for nm, idx in (("val", vi), ("fin", fi)):
            dl, T, b, ch, g = infer(m, data, idx, torch.device("cpu")); Sp = sig((data["Ls"][idx] + dl - b) / T)
            R[nm].append(dict(dabs=np.abs(dl).mean(), flip=(Sp.argmax(1) != data["S"][idx].argmax(1)).mean(), gate=g.mean(), chat=ch.mean(), dmean=dl.mean(0)))
    for nm in ("val", "fin"):
        r = R[nm]; dm = np.mean([x["dmean"] for x in r], 0)
        print(f"    {nm}: |Δ| {np.mean([x['dabs'] for x in r]):.3f} | đổi lớp argmax {np.mean([x['flip'] for x in r]):.1%} | cổng mở {np.mean([x['gate'] for x in r]):.1%} | ĉ TB {np.mean([x['chat'] for x in r]):.3f}"
              f"\n         Δ TB theo lớp " + " ".join(f"{c} {v:+.2f}" for c, v in zip(CLASSES, dm)), flush=True)
    print("\n[4] file nộp", flush=True)
    for nm in (f"t159_{a.tag}_keep", f"t159_{a.tag}_row", "t148_D"):
        f = OUT / nm / "results_final.csv"
        if not f.exists():
            print(f"    {nm}: KHÔNG có file"); continue
        d = pd.read_csv(f); q = d.conf.quantile([.5, .9, .99]).to_numpy()
        print(f"    {nm:20s}: {d.image_filename.nunique()} ảnh, {len(d)} dòng | dòng/lớp {d['class'].value_counts().sort_index().tolist()} | conf p50 {q[0]:.4f} p90 {q[1]:.4f} p99 {q[2]:.4f} "
              f"| conf>0.1 theo lớp {[int(x) for x in d[d.conf > 0.1]['class'].value_counts().reindex(range(N_CLS), fill_value=0)]}", flush=True)
    print("=== DONE t159_diag", flush=True)


if __name__ == "__main__":
    main()
