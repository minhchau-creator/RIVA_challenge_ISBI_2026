"""BLOCK 22 — Bảng precision / recall / F1 / số mẫu theo từng nhãn + accuracy + macro, và AP chính thức theo nhãn, từ file dự đoán hold-out
của s11 (GNN) hoặc s20 (fine-tune). Dùng để điền bảng 'kết quả theo từng nhãn' trong slide báo cáo.
Đánh giá trên các tế bào CÓ NHÃN mà detector đã tìm thấy (y_label >= 0, bỏ node GT thêm vào); dự đoán lớp = argmax của 8 logit (+ log(nilm_mult) cho NILM).

Chạy:  python src/s22_per_class_report.py --pred $RIVA_OUT/s11_stage2/gatv2_holdout_pred.csv --gt val
       python src/s22_per_class_report.py --pred $RIVA_OUT/s20_finetune/uni2-h_u4_holdout_pred.csv --gt val --topk 8 --dedup_px 15 --cls_pow 0.5 --extra_col p_lab --lab_pow 1
Kết quả: bảng in ra và <RIVA_OUT>/s22_report/<tên file>_per_class.csv
"""
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from config import OUT, ID2CLASS, NUM_CLASSES, NILM_ID
from s12_postprocess import logits_to_predictions, to_submission, LCOLS
from s17_challenge_metric import official, load_gt, restrict_gt, dedup_by_distance

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", default="val")
    ap.add_argument("--nilm_mult", type=float, default=1.0)
    ap.add_argument("--thr", type=float, default=0.001)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--dedup_px", type=float, default=0.0)
    ap.add_argument("--cls_pow", type=float, default=1.0)
    ap.add_argument("--det_pow", type=float, default=1.0)
    ap.add_argument("--extra_col", default="")
    ap.add_argument("--lab_pow", type=float, default=1.0)
    ap.add_argument("--box_size", type=float, default=100.0)
    ap.add_argument("--no_map", action="store_true")
    a = ap.parse_args()

    df = pd.read_csv(a.pred); df = df[df.gt_added == 0]
    lab = df[df.y_label >= 0]
    lg = lab[LCOLS].to_numpy().copy(); lg[:, NILM_ID] += np.log(a.nilm_mult)
    y, p = lab.y_label.to_numpy(), lg.argmax(1)
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=range(NUM_CLASSES), zero_division=0)
    acc = float((y == p).mean())
    tab = pd.DataFrame({"nhãn": [ID2CLASS[c] for c in range(NUM_CLASSES)], "số_mẫu": sup, "precision": pr, "recall": rc, "f1": f1})

    if not a.no_map:
        extra = a.extra_col if a.extra_col and a.extra_col in df.columns else None
        sub = to_submission(logits_to_predictions(dedup_by_distance(df, a.dedup_px), a.nilm_mult, a.thr, a.topk, a.det_pow, a.cls_pow, extra_col=extra, extra_pow=a.lab_pow), a.box_size)
        r = official(sub, restrict_gt(load_gt(a.gt), sub, strict=False), per_class=True)
        tab["AP"] = [r["per_class"].get(c, np.nan) for c in range(NUM_CLASSES)]
    macro = {"nhãn": "TRUNG BÌNH (macro)", "số_mẫu": int(sup.sum()), "precision": pr.mean(), "recall": rc.mean(), "f1": f1.mean()}
    if not a.no_map:
        macro["AP"] = r["map"]
    tab = pd.concat([tab, pd.DataFrame([macro])], ignore_index=True)

    print(f"{a.pred}\nHold-out: {len(lab)} tế bào có nhãn đã được detector tìm thấy | ACCURACY = {acc:.3f}")
    print(tab.round(3).to_string(index=False))
    if not a.no_map:
        print(f"\nmAP@[.5:.95] = {r['map']:.4f} | mAP50 {r['map_50']:.4f} | mAP75 {r['map_75']:.4f}")
    d = Path(os.environ.get("RIVA_OUT", OUT)) / "s22_report"; d.mkdir(parents=True, exist_ok=True)
    out = d / (Path(a.pred).stem + "_per_class.csv"); tab.assign(accuracy=acc).to_csv(out, index=False); print("Đã lưu", out)
