"""BLOCK 18 — Xếp hạng lại detection bằng bộ phân biệt 'tế bào CÓ NHÃN hay KHÔNG NHÃN' (mốc để so với fine-tune 9 lớp).
Ý tưởng: điểm chính thức là mAP, tính bằng cách xếp mọi hộp theo conf. Detector bắn ~170 hộp/ảnh nhưng chỉ ~16 tế bào có nhãn; hộp trên tế bào
không nhãn là dương tính giả và, nếu conf cao, chen lên trên hộp đúng. Script này huấn luyện một hồi quy logistic trên embedding UNI đã cache (s08)
để dự đoán P(có nhãn), rồi dùng conf mới = det_score^a x P(có nhãn)^b x p(lớp)^c và chấm bằng bộ chấm chính thức.
Quy trình: node chỉ lấy do detector tạo ra (source = 0). Fold theo slide (như pipeline): OOF cho ảnh train, rồi huấn luyện trên toàn bộ train và chấm hold-out (val).
Hai bộ đặc trưng: emb (embedding UNI của crop hẹp) và emb+prob (thêm xác suất 8 nhãn của giai đoạn 1).

Chạy:  python -u src/s18_rescore_probe.py --holdout_pred $RIVA_OUT/s11_stage2/gatv2_holdout_pred.csv --gt val
Thử nhỏ: python src/s18_rescore_probe.py --feats node_feats_limit_ho --holdout_pred outputs/pipeline_ver1/s11_stage2/gatv2_holdout_pred.csv --gt all
Kết quả: in AUC/AP của bộ phân biệt (OOF và hold-out, so với det_score một mình) và bảng mAP chính thức theo số mũ; lưu P(có nhãn) của hold-out vào <RIVA_WORK>/rescore/.
"""
import argparse
import glob
import itertools
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

from config import WORK, OUT, N_FOLDS
from s12_postprocess import logits_to_predictions, to_submission
from s17_challenge_metric import official, load_gt, restrict_gt, dedup_by_distance


def load_nodes(feats):
    E, P, T, DS, FO, IM, XY = [], [], [], [], [], [], []
    for p in sorted(glob.glob(str(WORK / feats / "*.npz"))):
        z = np.load(p); k = z["source"] == 0                       # chỉ node do detector tạo ra
        E.append(z["emb"][k, 0].astype(np.float32)); P.append(z["prob"][k, 0]); T.append((z["y_label"][k] >= 0).astype(np.float32))
        DS.append(z["det_score"][k]); FO.append(np.full(int(k.sum()), int(z["fold"]))); XY.append(z["xy"][k])
        IM.append(np.array([p.split("/")[-1][:-4] + ".png"] * int(k.sum())))
    cat = np.concatenate
    return cat(E), cat(P), cat(T), cat(DS), cat(FO), cat(IM), cat(XY)


def fit_predict(Xtr, ytr, Xte, wd, steps=300, lr=1e-2):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr = torch.from_numpy(Xtr).to(dev); Xte = torch.from_numpy(Xte).to(dev)
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    y = torch.from_numpy(ytr).to(dev)
    W = torch.zeros(Xtr.shape[1], device=dev, requires_grad=True); b = torch.zeros(1, device=dev, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(Xtr @ W + b, y) + wd * (W ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return torch.sigmoid(Xte @ W + b).cpu().numpy()


def key(img, x, y):
    return pd.Series(img).astype(str) + "|" + pd.Series(np.round(x, 2)).astype(str) + "|" + pd.Series(np.round(y, 2)).astype(str)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="node_feats")
    ap.add_argument("--holdout_pred", required=True)
    ap.add_argument("--gt", default="val")
    ap.add_argument("--wds", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2])
    ap.add_argument("--lab_pow", type=float, nargs="+", default=[0, 0.5, 1, 2])
    ap.add_argument("--cls_pow", type=float, nargs="+", default=[1, 0.5, 0.25])
    ap.add_argument("--det_pow", type=float, nargs="+", default=[1])
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--dedup_px", type=float, default=15)
    ap.add_argument("--thr", type=float, default=0.001)
    a = ap.parse_args()

    E, P, T, DS, FO, IM, XY = load_nodes(a.feats)
    tr, ho = FO >= 0, FO == -1
    print(f"{len(T)} node (detector) | có nhãn {100 * T.mean():.1f}% | train {int(tr.sum())}, hold-out {int(ho.sum())}")
    print(f"MỐC: det_score một mình dự đoán 'có nhãn': OOF-train AUC {roc_auc_score(T[tr], DS[tr]):.3f} AP {average_precision_score(T[tr], DS[tr]):.3f} | hold-out AUC {roc_auc_score(T[ho], DS[ho]):.3f} AP {average_precision_score(T[ho], DS[ho]):.3f}\n")

    df = pd.read_csv(a.holdout_pred); df = df[df.gt_added == 0].copy()
    df["key"] = key(df.image_filename.values, df.x.to_numpy(), df.y.to_numpy()).values
    gts = restrict_gt(load_gt(a.gt), df, strict=False)
    plab = {}
    for name, X in (("emb", E), ("emb+prob", np.concatenate([E, P], 1))):
        t0 = time.time(); best = None
        for wd in a.wds:
            oof = np.full(len(T), np.nan, dtype=np.float32)
            for f in range(N_FOLDS):
                te = FO == f
                if te.any():
                    oof[te] = fit_predict(X[tr & ~te], T[tr & ~te], X[te], wd)
            ap_ = average_precision_score(T[tr], oof[tr])
            if best is None or ap_ > best[0]: best = (ap_, roc_auc_score(T[tr], oof[tr]), wd, oof)
        ap_oof, auc_oof, wd, oof = best
        p_ho = fit_predict(X[tr], T[tr], X[ho], wd)
        comb = DS[ho] * p_ho
        print(f"[{name}] wd={wd:g} ({time.time() - t0:.0f}s) | OOF AUC {auc_oof:.3f} AP {ap_oof:.3f} | HOLD-OUT AUC {roc_auc_score(T[ho], p_ho):.3f} AP {average_precision_score(T[ho], p_ho):.3f}"
              f" | det_score x P(có nhãn): AUC {roc_auc_score(T[ho], comb):.3f} AP {average_precision_score(T[ho], comb):.3f}")
        d = pd.DataFrame({"key": key(IM[ho], XY[ho, 0], XY[ho, 1]).values, "p_lab": p_ho})
        d.to_csv((WORK / "rescore").mkdir(exist_ok=True) or WORK / "rescore" / f"plab_{name.replace('+', '_')}.csv", index=False)
        plab[name] = d.drop_duplicates("key").set_index("key")["p_lab"]

    print("\n=== mAP CHÍNH THỨC trên hold-out (lab_pow = 0 là không xếp hạng lại) ===")
    rows = []
    for name in plab:
        dd = df.copy(); dd["p_lab"] = dd["key"].map(plab[name])
        miss = dd["p_lab"].isna().mean()
        if miss > 0: print(f"  ({name}: {100 * miss:.1f}% detection không ghép được P(có nhãn), đặt = 1)"); dd["p_lab"] = dd["p_lab"].fillna(1.0)
        dd = dedup_by_distance(dd, a.dedup_px)
        for lp, cp, dp in itertools.product(a.lab_pow, a.cls_pow, a.det_pow):
            sub = to_submission(logits_to_predictions(dd, 1.0, a.thr, a.topk, dp, cp, extra_col="p_lab", extra_pow=lp))
            r = official(sub, gts)
            rows.append(dict(đặc_trưng=name, lab_pow=lp, cls_pow=cp, det_pow=dp, mAP=r["map"], mAP50=r["map_50"], mAP75=r["map_75"], AR100=r["mar_100"]))
            print(f"  {name:9s} lab_pow={lp:<4} cls_pow={cp:<4} det_pow={dp:<3} -> mAP {r['map']:.4f} | mAP50 {r['map_50']:.4f} | mAP75 {r['map_75']:.4f}")
    out = pd.DataFrame(rows).sort_values("mAP", ascending=False)
    print("\nXẾP HẠNG:\n" + out.round(4).head(12).to_string(index=False))
    base = out[(out.lab_pow == 0)].mAP.max()
    print(f"\nTốt nhất không xếp hạng lại: {base:.4f} | tốt nhất có xếp hạng lại: {out.mAP.max():.4f} ({out.mAP.max() - base:+.4f})")
    d = OUT / "s18_rescore"; d.mkdir(parents=True, exist_ok=True); out.to_csv(d / "rescore_sweep.csv", index=False)
