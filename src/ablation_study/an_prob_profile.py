"""PHÂN TÍCH · xác suất v5 (UNI2-h + LoRA) và v6 (head cây) khi đoán INFL / LSIL / ASCUS / HSIL / ASCH + THỬ cây tầng 2 trên xác suất. CPU ~3 phút.
Vào: stage4/oof_t90_flat_allR_an.csv (OOF train, từ t90 --save_oof) + pred val pred_MS_bgC.csv (v5) / pred_MS_bgC_t90_flat_allR_cw0.csv (v6).
1) Hồ sơ từng lớp thật: % đúng hạng 1 / lớp thật ở hạng 2 / hạng >= 3, trung vị p(lớp thật) và p(lớp đoán) (%), đoán thành gì.
2) Cặp nhầm (thật -> đoán): trung vị p(đoán) vs p(thật), chênh lệch (điểm %), % 'sát nút' (chênh < 10 điểm), % lớp thật đứng hạng 2.
3) Cây tầng 2 ("cây cho xác suất"): HGB nhỏ học trên [log p(c|tế bào) 8 lớp, top1, top2, top1−top2, entropy, logit p_tb] của v6 -> lớp thật.
   OOF theo đúng fold slide của pipeline. So với v6: acc / macro-F1 / recall (argmax) và AP mức nút p(c)·p_tb (mọi nút, kể cả nền; KHÔNG có det).
   Bản 'cân bằng' = trọng số lớp (đẩy lớp hiếm lên trong argmax). Ghi pred cho t51: pred_MS_bgC_t90_flat_allR_cw0_casc / _cascbal.
Chạy:  bash -c "source configs/riva_env.sh && python -u src/ablation_study/an_prob_profile.py"
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, CLASSES   # noqa: E402

K = len(CLASSES); FOCUS = ["INFL", "LSIL", "ASCUS", "HSIL", "ASCH"]
PAIRS = [("ASCUS", "INFL"), ("ASCUS", "LSIL"), ("ASCH", "HSIL"), ("ASCH", "INFL"), ("LSIL", "INFL"), ("INFL", "LSIL"), ("HSIL", "SCC"), ("INFL", "NILM")]
V6 = "MS_bgC_t90_flat_allR_cw0"


def node_ap(score, pos):
    o = np.argsort(-score, kind="stable"); t = pos[o]; tp = np.cumsum(t)
    return float((tp / np.arange(1, len(t) + 1) * t).sum() / max(t.sum(), 1))


def profile(tag, Pc, y):
    am = Pc.argmax(1); rows = []
    for t in FOCUS:
        c = CLASSES.index(t); m = y == c
        if m.sum() == 0:
            continue
        rk = (Pc[m] > Pc[m, c][:, None]).sum(1) + 1; vc = pd.Series(am[m]).value_counts(normalize=True).head(3)
        rows.append({"lớp thật": t, "n": int(m.sum()), "đúng (hạng 1) %": 100 * np.mean(rk == 1), "hạng 2 %": 100 * np.mean(rk == 2), "hạng >=3 %": 100 * np.mean(rk >= 3),
                     "p(thật) tv %": 100 * np.median(Pc[m, c]), "p(top1) tv %": 100 * np.median(Pc[m].max(1)),
                     "đoán thành": " · ".join(f"{CLASSES[i]} {100 * v:.0f}%" for i, v in vc.items())})
    print(f"\n== 1) {tag}: hồ sơ theo lớp THẬT (xác suất p(lớp | tế bào), %)\n" + pd.DataFrame(rows).round(1).to_string(index=False), flush=True)
    rows = []
    for t, p in PAIRS:
        ct, cp = CLASSES.index(t), CLASSES.index(p); m = (y == ct) & (am == cp)
        if m.sum() == 0:
            continue
        gap = 100 * (Pc[m, cp] - Pc[m, ct]); rk = (Pc[m] > Pc[m, ct][:, None]).sum(1) + 1
        rows.append({"thật -> đoán": f"{t} -> {p}", "n": int(m.sum()), f"% của lớp thật": 100 * m.sum() / max((y == ct).sum(), 1),
                     "p(đoán) tv": 100 * np.median(Pc[m, cp]), "p(thật) tv": 100 * np.median(Pc[m, ct]), "chênh tv (điểm)": np.median(gap),
                     "sát nút <10 điểm %": 100 * np.mean(gap < 10), "thật ở hạng 2 %": 100 * np.mean(rk == 2)})
    print(f"== 2) {tag}: CẶP NHẦM (trung vị, %)\n" + pd.DataFrame(rows).round(1).to_string(index=False), flush=True)


def feats(Pc, ptb):
    L = np.log(np.clip(Pc, 1e-9, 1)); s = -np.sort(-Pc, 1); ent = -(Pc * L).sum(1); ptb = np.clip(ptb, 1e-6, 1 - 1e-6)
    return np.c_[L, s[:, 0], s[:, 1], s[:, 0] - s[:, 1], ent, np.log(ptb / (1 - ptb))]


def model(bal):
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    return HGB(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced" if bal else None, random_state=0)


def predict_full(m, X):
    P = np.zeros((len(X), K)); P[:, m.classes_.astype(int)] = m.predict_proba(X); return P


def cls_metrics(tag, Pc, y):
    z = Pc.argmax(1); rec = np.array([np.mean(z[y == c] == c) if (y == c).any() else np.nan for c in range(K)])
    prec = np.array([np.mean(y[z == c] == c) if (z == c).any() else 0 for c in range(K)]); f1 = np.nan_to_num(2 * rec * prec / np.maximum(rec + prec, 1e-9))
    return dict(ban=tag, acc=float((z == y).mean()), macro_F1=float(f1.mean()), **{f"R_{c}": r for c, r in zip(CLASSES, rec)})


def main():
    from sklearn.metrics import confusion_matrix
    O = pd.read_csv(WORK / "stage4" / "oof_t90_flat_allR_an.csv"); y = O.Y.to_numpy(int); lab = y < K
    J6 = O[[f"v6_{c}" for c in range(K)]].to_numpy(); J5 = O[[f"v5_{c}" for c in range(K)]].to_numpy()
    pt6, pt5 = J6.sum(1), J5.sum(1); P6, P5 = J6 / np.clip(pt6[:, None], 1e-12, None), J5 / np.clip(pt5[:, None], 1e-12, None)
    print(f"[prof] OOF train: {len(O)} nút, {lab.sum()} có nhãn", flush=True)
    profile("v5 (UNI2-h + LoRA) · OOF train", P5[lab], y[lab]); profile("v6 (head cây) · OOF train", P6[lab], y[lab])
    vals = {}
    for tag, n in (("v5", "MS_bgC"), ("v6", V6)):
        f = WORK / "stage4" / f"pred_{n}.csv"
        if f.exists():
            d = pd.read_csv(f); vals[tag] = d
            v = d[(d.split == "val") & (d.y_label >= 0)]; Pc = np.exp(v[[f"logit_{c}" for c in range(K)]].to_numpy()); Pc /= Pc.sum(1, keepdims=True)
            profile(f"{tag} · VAL (nút Co-DETR)", Pc, v.y_label.to_numpy(int))
        else:
            print(f"[prof] thiếu {f.name} -> bỏ val {tag}", flush=True)
    # 3) cây tầng 2 trên xác suất v6
    X = feats(P6, pt6); fold = O.fold.to_numpy(); res, aps = [cls_metrics("v6", P6[lab], y[lab])], {"v6": [node_ap(J6[:, c], y == c) for c in range(K)]}
    for bal in (False, True):
        nm = "cascbal" if bal else "casc"; Pq = np.zeros_like(P6)
        for g in np.unique(fold):
            tr = lab & (fold != g); te = fold == g; Pq[te] = predict_full(model(bal).fit(X[tr], y[tr]), X[te])
        res.append(cls_metrics(nm, Pq[lab], y[lab])); aps[nm] = [node_ap(Pq[:, c] * pt6, y == c) for c in range(K)]
        if bal:
            print("\n== confusion OOF train của cây tầng 2 CÂN BẰNG (hàng = thật)\n" + pd.DataFrame(confusion_matrix(y[lab], Pq[lab].argmax(1), labels=range(K)), CLASSES, CLASSES).to_string(), flush=True)
    pd.set_option("display.width", 250)
    print("\n== 3a) Cây tầng 2 · OOF train (argmax, tế bào có nhãn)\n" + pd.DataFrame(res).round(3).to_string(index=False), flush=True)
    A = pd.DataFrame(aps, index=CLASSES).T; A["TB8"] = A.mean(1)
    print("== 3b) AP mức nút p(c)·p_tb (mọi nút OOF train, không det)\n" + A.round(4).to_string(), flush=True)
    if "v6" in vals:                                                          # học trên toàn bộ OOF train -> áp cho nút val / test của v6, ghi pred cho t51
        d = vals["v6"]; Pc = np.exp(d[[f"logit_{c}" for c in range(K)]].to_numpy()); Pc /= Pc.sum(1, keepdims=True); Xv = feats(Pc, d.plab.to_numpy())
        v = (d.split == "val").to_numpy() & (d.y_label >= 0).to_numpy(); yv = d.y_label.to_numpy(int)
        det = (d.split == "val").to_numpy() & ~d.source_gt.astype(bool).to_numpy(); res, aps = [cls_metrics("v6", Pc[v], yv[v])], {"v6": [node_ap(Pc[det, c] * d.plab.to_numpy()[det], yv[det] == c) for c in range(K)]}
        for bal in (False, True):
            nm = "cascbal" if bal else "casc"; Pq = predict_full(model(bal).fit(X[lab], y[lab]), Xv)
            res.append(cls_metrics(nm, Pq[v], yv[v])); aps[nm] = [node_ap(Pq[det, c] * d.plab.to_numpy()[det], yv[det] == c) for c in range(K)]
            q = d.copy(); q[[f"logit_{c}" for c in range(K)]] = np.log(np.clip(Pq, 1e-8, 1)); q.to_csv(WORK / "stage4" / f"pred_{V6}_{nm}.csv", index=False, float_format="%.5f")
        print("\n== 3c) Cây tầng 2 · VAL (sạch cho phân loại)\n" + pd.DataFrame(res).round(3).to_string(index=False), flush=True)
        A = pd.DataFrame(aps, index=CLASSES).T; A["TB8"] = A.mean(1); print("== 3d) AP mức nút val p(c)·p_tb (không det)\n" + A.round(4).to_string(), flush=True)
    print("=== DONE", flush=True)


if __name__ == "__main__":
    main()
