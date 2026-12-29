"""BÁO CÁO CHI TIẾT trên val (cho ablation): phát hiện, phân loại, đầu cuối, mAP — cho MỘT hệ thống (một bộ file pred tầng 4).
- Phát hiện (không phân lớp): detection = nút không phải GT thêm vào; đúng khi được ghép với GT (y_label >= 0, ghép Hungarian của t18).
  Quét ngưỡng det_score -> precision / recall / F1, báo ngưỡng có F1 cao nhất và recall khi giữ mọi detection.
- Phân loại (trên các detection đã ghép GT): accuracy, macro-F1, precision / recall / F1 từng lớp (argmax).
- Đầu cuối tại ngưỡng đó: dự đoán = (vị trí, argmax lớp); TP khi ghép GT cùng lớp; FN gồm cả GT bị sót.
- mAP50-95 / mAP50 / mAP75 (bộ chấm chính thức, cấu hình nộp bài: top-k, α, dedup) + AP từng lớp.
--lora: dùng xác suất UNI2-h LoRA (cột plora_* của file pred, từ t56) thay cho tầng 4 -> hệ thống "RT-DETR + LoRA".

Chạy:  python src/ablation_study/t58_report.py --name v3 --preds C_s0 C_s1 C_s2
       python src/ablation_study/t58_report.py --name v3_lora_e2e --preds E_s0 E_s1 E_s2
       python src/ablation_study/t58_report.py --name rtdetr_lora --preds CN_s0 --lora
Kết quả: <RIVA3_OUT>/t58_report/<tên>_{summary.json, per_class.csv, confusion.csv}
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # module của pipeline 3
from config import OUT, ANN_DIR, CLASSES
from t51_submit import load_probs, lora_mix, make_rows, official_map

N = len(CLASSES)


def prf(tp, fp, fn):
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-12)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--lora", action="store_true"); ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=1.25); ap.add_argument("--dedup", type=float, default=8.0)
    a = ap.parse_args()
    base, P = load_probs(a.preds)
    if a.lora:
        assert base.attrs.get("plora") is not None, "file pred không có cột plora_* (chạy t56 rồi t42 trên node_feats có plora)"
        P = lora_mix(base, P, 1.0)
    v = (base.split == "val").to_numpy()
    b, P = base[v].reset_index(drop=True), P[v]
    gts = pd.read_csv(ANN_DIR / "val.csv")
    gts = gts[gts.image_filename.isin(set(b.image_filename))]
    y, s, pred = b.y_label.to_numpy(), b.det_score.to_numpy(), P.argmax(1)
    hit, n_gt = y >= 0, len(gts)

    # 1) phát hiện không phân lớp
    thr = np.unique(np.quantile(s, np.linspace(0, 0.995, 400)))
    sweep = [(t, *prf(int((hit & (s >= t)).sum()), int((~hit & (s >= t)).sum()), n_gt - int((hit & (s >= t)).sum()))) for t in thr]
    t_best, p_d, r_d, f_d = max(sweep, key=lambda x: x[3])
    det = dict(n_gt=n_gt, n_det=int(len(b)), recall_all=float(hit.sum() / n_gt), thr=float(t_best), precision=p_d, recall=r_d, f1=f_d)

    # 2) phân loại trên detection đã ghép GT
    yc, pc = y[hit], pred[hit]
    cm = np.zeros((N, N), int); np.add.at(cm, (yc, pc), 1)
    rows = []
    keep = s >= t_best
    for c in range(N):
        cp, cr, cf = prf(cm[c, c], cm[:, c].sum() - cm[c, c], cm[c].sum() - cm[c, c])
        tp = int((keep & hit & (pred == c) & (y == c)).sum()); fp = int((keep & (pred == c)).sum()) - tp
        ep, er, ef = prf(tp, fp, int((gts["class"] == c).sum()) - tp)
        rows.append(dict(cls=CLASSES[c], n_gt=int((gts["class"] == c).sum()), cls_precision=cp, cls_recall=cr, cls_f1=cf,
                         e2e_precision=ep, e2e_recall=er, e2e_f1=ef))
    present = [r for r in rows if r["n_gt"] > 0]
    cls = dict(accuracy=float((yc == pc).mean()), macro_f1=float(np.mean([r["cls_f1"] for r in present])),
               e2e_macro_f1=float(np.mean([r["e2e_f1"] for r in present])))

    # 3) mAP (bộ chấm chính thức) tổng + từng lớp
    sub = make_rows(b, P, a.topk, a.alpha, 100.0, 0.0, a.dedup)
    G = gts[["image_filename", "x", "y", "width", "height", "class"]]
    m = official_map(sub, G)
    for r, c in zip(rows, range(N)):
        r["AP50_95"] = official_map(sub[sub["class"] == c], G[G["class"] == c])["map"] if r["n_gt"] else float("nan")
    per = pd.DataFrame(rows)

    d = OUT / "t58_report"; d.mkdir(parents=True, exist_ok=True)
    summary = dict(name=a.name, preds=a.preds, lora=a.lora, detection=det, classification=cls, map=m)
    (d / f"{a.name}_summary.json").write_text(json.dumps(summary, indent=1))
    per.to_csv(d / f"{a.name}_per_class.csv", index=False, float_format="%.4f")
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(d / f"{a.name}_confusion.csv")
    pd.set_option("display.width", 200)
    print(f"== {a.name} (val, {b.image_filename.nunique()} ảnh, {n_gt} GT) ==")
    print(f"PHÁT HIỆN: recall (mọi detection) {det['recall_all']:.3f} | tại ngưỡng {t_best:.3f}: P {p_d:.3f} R {r_d:.3f} F1 {f_d:.3f}")
    print(f"PHÂN LOẠI (trên tế bào phát hiện đúng): acc {cls['accuracy']:.3f} | macro-F1 {cls['macro_f1']:.3f} | đầu cuối macro-F1 {cls['e2e_macro_f1']:.3f}")
    print(f"mAP50-95 {m['map']:.4f} | mAP50 {m['map_50']:.4f} | mAP75 {m['map_75']:.4f}")
    print(per.round(3).to_string(index=False))
    print("->", d)
