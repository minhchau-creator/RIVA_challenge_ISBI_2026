"""PHÂN TÍCH · AP của từng lớp đang MẤT ở đâu? (CPU ~2 phút, dùng v5 OOF trên nút RT-DETR ảnh train — không ảnh nào bị model của chính nó thấy)
Điểm mỗi nút cho lớp c giống stage 3: conf_c = det^1.25 · p(c | tế bào) · p_tb (τ cộng hằng số theo lớp -> không đổi thứ hạng trong lớp, bỏ qua).
Bỏ nút 'gt_added' (GT không được phát hiện, không phải detection thật). AP ở mức NÚT (xấp xỉ, không phải mAP50-95 box).
1) AP oracle: AP gốc so với AP khi XOÁ khỏi bảng xếp hạng từng loại âm tính:
     nền (detection không khớp GT -> p_tb hoàn hảo) | tế bào INFL thật | tế bào lớp khác. Loại nào xoá đi mà AP tăng nhiều = nút thắt.
   + phần trăm âm tính đứng TRÊN trung vị dương tính theo từng loại.
2) INFL vs LSIL / ASCUS / ASCH / HSIL / NILM bằng log p(c | tế bào) của v5:
     AUC TOÀN CỤC (mọi ảnh trộn lẫn, đúng cách mAP chấm) vs AUC TRONG CÙNG ẢNH (chỉ so cặp trong một ảnh)
     vs AUC toàn cục sau khi TRỪ MẶT BẰNG ẢNH (trung bình log p(c) của các nút trong ảnh, trọng số p_tb).
   Trong-ảnh >> toàn cục -> lỗi nằm ở mức ẢNH (ảnh bất thường đẩy p(c) mọi tế bào lên) -> sửa bằng chuẩn hoá theo ảnh.
Chạy:  python -u src/ablation_study/an_ap_loss.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, CLASSES   # noqa: E402

INFL = CLASSES.index("INFL")


def ap(score, pos):
    o = np.argsort(-score, kind="stable"); t = pos[o]; tp = np.cumsum(t); prec = tp / np.arange(1, len(t) + 1)
    return float((prec * t).sum() / max(t.sum(), 1))


def auc(s_pos, s_neg):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(np.r_[np.ones(len(s_pos)), np.zeros(len(s_neg))], np.r_[s_pos, s_neg]) if len(s_pos) and len(s_neg) else np.nan


def main():
    P = pd.read_csv(WORK / "stage4" / "pred_MS_bg_oofall.csv")
    if "source_gt" in P:
        P = P[~P.source_gt.astype(bool)]
    P = P[P.split == "train"].reset_index(drop=True)
    y = P.y_label.to_numpy().astype(int); ptb = np.clip(P.plab.to_numpy(float), 1e-6, 1); det = np.clip(P.det_score.to_numpy(float), 1e-6, 1)
    LP = P[[f"logit_{c}" for c in range(len(CLASSES))]].to_numpy(float)
    print(f"[ap] {len(P)} detection train ({P.image_filename.nunique()} ảnh) | nền (y=-1) {np.mean(y < 0):.1%}", flush=True)
    rows = []
    for c, name in enumerate(CLASSES):
        pos = y == c
        if pos.sum() < 20:
            continue
        s = 1.25 * np.log(det) + LP[:, c] + np.log(ptb); r = dict(lop=name, n_duong=int(pos.sum()), AP=ap(s, pos))
        typ = {"nen": y < 0, "INFL": (y == INFL) & ~pos, "lop_khac": (y >= 0) & (y != INFL) & ~pos}
        thr = np.median(s[pos]); above = (~pos) & (s > thr)
        for k, m in typ.items():
            keep = ~m; r[f"AP_xoa_{k}"] = ap(s[keep], pos[keep]); r[f"%am_tren_tv_{k}"] = 100 * (above & m).sum() / max(above.sum(), 1)
        rows.append(r)
    A = pd.DataFrame(rows)
    for k in ("nen", "INFL", "lop_khac"):
        A[f"+{k}"] = A[f"AP_xoa_{k}"] - A.AP
    pd.set_option("display.width", 250)
    print("\n== 1) AP mức nút theo lớp. +X = AP tăng thêm nếu loại âm tính X biến mất khỏi bảng xếp hạng (oracle). %am_tren_tv_X = trong các âm tính xếp TRÊN trung vị dương tính, bao nhiêu % là X\n"
          + A[["lop", "n_duong", "AP", "+nen", "+INFL", "+lop_khac", "%am_tren_tv_nen", "%am_tren_tv_INFL", "%am_tren_tv_lop_khac"]].round(3).to_string(index=False), flush=True)
    print(f"   trung bình 8 lớp: AP {A.AP.mean():.3f} | +nền {A['+nen'].mean():+.3f} | +INFL {A['+INFL'].mean():+.3f} | +lớp khác {A['+lop_khac'].mean():+.3f}", flush=True)
    # 2) toàn cục vs trong ảnh vs trừ mặt bằng ảnh
    img = P.image_filename.to_numpy(); w = ptb / pd.Series(ptb).groupby(img).transform("sum").to_numpy()
    base = pd.DataFrame(LP * w[:, None]).groupby(img).transform("sum").to_numpy()   # mặt bằng ảnh = TB log p(c) trọng số p_tb
    rows = []
    for o in ("LSIL", "ASCUS", "ASCH", "HSIL", "NILM"):
        c = CLASSES.index(o); mp, mn = y == c, y == INFL
        within = []; npair = []
        for f in np.unique(img[mp]):
            a, b = mp & (img == f), mn & (img == f)
            if a.any() and b.any():
                within.append(auc(LP[a, c], LP[b, c])); npair.append(a.sum() * b.sum())
        sh = np.mean([(img[mp] == f).any() and (img[mn] == f).any() for f in np.unique(img[mp])])
        rows.append(dict(cap=f"{o} vs INFL (theo p({o}))", n=int(mp.sum()), anh_co_ca_hai=f"{sh:.0%}",
                         AUC_toan_cuc=auc(LP[mp, c], LP[mn, c]), AUC_trong_anh=np.average(within, weights=npair) if within else np.nan,
                         AUC_tru_mat_bang=auc(LP[mp, c] - base[mp, c], LP[mn, c] - base[mn, c]),
                         AUC_conf_toan_cuc=auc((1.25 * np.log(det) + LP[:, c] + np.log(ptb))[mp], (1.25 * np.log(det) + LP[:, c] + np.log(ptb))[mn])))
    B = pd.DataFrame(rows)
    print("\n== 2) Tách INFL khỏi lớp X bằng p(X | tế bào) của v5. toàn cục = cách mAP chấm; trong_anh = chỉ so cặp cùng ảnh; tru_mat_bang = toàn cục sau chuẩn hoá theo ảnh; conf = điểm stage 3 đầy đủ\n"
          + B.round(3).to_string(index=False), flush=True)
    od = OUT / "an_infl"; od.mkdir(parents=True, exist_ok=True); A.to_csv(od / "ap_loss.csv", index=False, float_format="%.4f"); B.to_csv(od / "auc_image_level.csv", index=False, float_format="%.4f")
    print(f"-> {od}\n=== DONE", flush=True)


if __name__ == "__main__":
    main()
