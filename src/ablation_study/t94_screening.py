"""v7 #10 · GÓC NHÌN SÀNG LỌC: v6 có bỏ sót tế bào bất thường không? (không đổi file nộp, không ảnh hưởng mAP)
Tế bào = detection val đã ghép GT (y_label >= 0), như t91. Xác suất 8 lớp sau chỉnh logit τ (như t51).
Điểm bất thường s = p(ASCUS) + p(LSIL) + p(ASCH) + p(HSIL) + p(SCC) (chia theo tổng 8 lớp). Lành = NILM, ENDO, INFL.
Báo: AUC lành/bất thường; độ nhạy / độ đặc hiệu của argmax; độ đặc hiệu tại độ nhạy 80 / 90 / 95 % (ngưỡng chọn trên CHÍNH val -> chỉ minh hoạ);
độ nhạy từng lớp bất thường tại các ngưỡng đó; đường ROC.
Chạy:  python src/ablation_study/t94_screening.py [--preds MS_bg MS_bg_t90_flat_allR_cw0 --tau 1]
Kết quả: <RIVA3_OUT>/t94_screening_tau<τ>/{screening.csv, per_class_sens.csv, roc.png}
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import OUT, CLASSES                                            # noqa: E402
from t51_submit import load_probs, adjust, class_prior                     # noqa: E402

ABN = [CLASSES.index(c) for c in ("ASCUS", "LSIL", "ASCH", "HSIL", "SCC")]
RES = OUT / "t94_screening"
NAME = {"MS_bg": "v5", "MS_bg_t90_flat_allR_cw0": "v6 (flat_allR)"}


def cells(name, tau):
    base, P = load_probs([name]); m = ((base.split == "val") & (base.y_label >= 0)).to_numpy()
    P = adjust(P, tau, 0.0, None, class_prior())[m]; P = P / P.sum(1, keepdims=True)
    y = base.y_label.to_numpy()[m].astype(int); key = base[m][["image_filename", "x", "y"]].reset_index(drop=True)
    return key.assign(y=y, s=P[:, ABN].sum(1), am=P.argmax(1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--preds", nargs="+", default=["MS_bg", "MS_bg_t90_flat_allR_cw0"]); ap.add_argument("--tau", type=float, default=1.0)
    a = ap.parse_args(); RES = OUT / f"t94_screening_tau{a.tau:g}"; RES.mkdir(parents=True, exist_ok=True); rows, rows_c = [], []; fig, ax = plt.subplots(figsize=(6.5, 6.2))
    for k, n in enumerate(a.preds):
        d = cells(n, a.tau); ab = np.isin(d.y, ABN); lab = NAME.get(n, n)
        auc = roc_auc_score(ab, d.s); am_ab = np.isin(d.am, ABN)
        r = dict(model=lab, n_lanh=int((~ab).sum()), n_bat_thuong=int(ab.sum()), AUC=auc, argmax_do_nhay=am_ab[ab].mean(), argmax_do_dac_hieu=(~am_ab[~ab]).mean())
        fpr, tpr, thr = roc_curve(ab, d.s); ax.plot(fpr, tpr, lw=2, color=["#2a78d6", "#d95f02", "#2e9e62", "#7a52c7"][k % 4], label=f"{lab} · AUC {auc:.3f}")
        ax.plot(1 - r["argmax_do_dac_hieu"], r["argmax_do_nhay"], "o", ms=8, color=["#2a78d6", "#d95f02", "#2e9e62", "#7a52c7"][k % 4])
        for target in (0.80, 0.90, 0.95):
            t = thr[np.argmax(tpr >= target)]; flag = d.s >= t
            r[f"dac_hieu@nhay{int(target * 100)}"] = (~flag[~ab]).mean(); r[f"nguong@nhay{int(target * 100)}"] = t
            for c in ABN:
                mc = d.y == c; rows_c.append(dict(model=lab, do_nhay_muc_tieu=target, lop=CLASSES[c], n=int(mc.sum()), do_nhay_lop=flag[mc].mean()))
        rows.append(r)
    ax.plot([0, 1], [0, 1], ls="--", color="#aab3bf", lw=1); ax.set_xlabel("1 − độ đặc hiệu (tế bào lành bị báo bất thường)"); ax.set_ylabel("Độ nhạy (tế bào bất thường được phát hiện)")
    ax.set_title(f"Sàng lọc lành / bất thường, val RIVA (τ = {a.tau:g})\nđiểm bất thường = tổng p(ASCUS, LSIL, ASCH, HSIL, SCC) · chấm tròn = argmax", fontsize=10.5)
    ax.legend(loc="lower right"); fig.savefig(RES / "roc.png", dpi=150, bbox_inches="tight")
    S = pd.DataFrame(rows); S.to_csv(RES / "screening.csv", index=False, float_format="%.4f"); C = pd.DataFrame(rows_c); C.to_csv(RES / "per_class_sens.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 220)
    print("Lành = NILM/ENDO/INFL; bất thường = ASCUS/LSIL/ASCH/HSIL/SCC. Ngưỡng @độ nhạy chọn trên chính val (minh hoạ):\n" + S.round(3).T.to_string())
    print("\nĐộ nhạy TỪNG LỚP bất thường tại mỗi mức độ nhạy mục tiêu:\n" + C.pivot_table(index=["do_nhay_muc_tieu", "lop"], columns="model", values="do_nhay_lop").round(2).to_string())
    print("->", RES)
