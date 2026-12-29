"""PHÂN TÍCH LỖI ASCUS / ASCH (CPU ~2 phút). Mỗi tầng của pipeline có làm mất ASCUS / ASCH không?
 0) CellposeSAM: % GT có mask nhân chứa điểm GT (theo lớp).
 1) Detector: recall theo lớp (RT-DETR trên ảnh train: nút det khớp GT / tổng GT; Co-DETR trên val — bị thổi phồng) + det_score trung vị của GT tìm được.
 2) Phân loại (v5 = UNI2-h + LoRA, v6 = head cây; OOF train + val): AUC một-lớp-với-còn-lại của p(c | tế bào), trung vị p(c) ở tế bào lớp c và lớp khác,
    'khi model tin nhất là c thì thật ra là gì' (thành phần lớp thật của 50 tế bào có nhãn có p(c) cao nhất).
 3) Bản nộp (ảnh FINAL / test, nút Co-DETR, v6): bao nhiêu tế bào có c ở hạng 1 / 2, phân phối p(c); conf các dòng lớp c trong file nộp so với lớp khác;
    p(c) trung bình theo TIỀN TỐ chẩn đoán slide trong tên ảnh (chỉ để kiểm tra model có tín hiệu cấp slide không; pipeline KHÔNG dùng tên ảnh).
Chạy:  bash -c "source configs/riva_env.sh && python -u src/ablation_study/an_asc_error.py"   (cần submission: chạy stage3_postprocess.sh trước, script tự gọi nếu thiếu)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, CLASSES, load_annotations, to_geom   # noqa: E402

K = len(CLASSES); FOC = ["ASCUS", "ASCH", "LSIL", "HSIL", "INFL", "NILM"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)


def cond(d):
    P = np.exp(d[[f"logit_{c}" for c in range(K)]].to_numpy(float)); return P / P.sum(1, keepdims=True)


def main():
    from sklearn.metrics import roc_auc_score
    ann = load_annotations(); xy = to_geom(ann[["x", "y"]].to_numpy()); ann["cls"] = ann["class"].map(dict(enumerate(CLASSES)))
    # 0) CellposeSAM
    nf = WORK / "nuclei.csv"
    if nf.exists():
        nuc = pd.read_csv(nf); N = {f: g for f, g in nuc.groupby("image_filename")}; d = np.full(len(ann), np.inf)
        for f, ii in ann.groupby("image_filename").indices.items():
            if f in N:
                d[ii] = cKDTree(N[f][["cx", "cy"]].to_numpy()).query(xy[ii])[0]
        print("== 0) CellposeSAM: % GT có tâm nhân trong 10 px\n" + ann.assign(ok=d <= 10).groupby("cls").ok.mean().reindex(CLASSES).mul(100).round(0).to_string(), flush=True)
    else:
        print("== 0) bỏ qua (không có nuclei.csv trên Kaggle; đo local: ASCUS 95 %, ASCH 94 % có mask, ngang lớp khác)", flush=True)
    # 1) detector
    P = pd.read_csv(WORK / "stage4" / "pred_MS_bg_oofall.csv"); P = P[P.split == "train"]; g = P.source_gt.astype(bool)
    rows = []
    for c, name in enumerate(CLASSES):
        det, add = ((P.y_label == c) & ~g).sum(), ((P.y_label == c) & g).sum()
        rows.append(dict(lop=name, GT_train=int(det + add), recall_RTDETR=det / max(det + add, 1), det_tv_GT_tim_duoc=P.det_score[(P.y_label == c) & ~g].median()))
    R = pd.DataFrame(rows)
    C = WORK / "stage4" / "pred_MS_bgC.csv"
    if C.exists():
        Q = pd.read_csv(C); Q = Q[Q.split == "val"]; gq = Q.source_gt.astype(bool)
        R["recall_CoDETR_val"] = [((Q.y_label == c) & ~gq).sum() / max((Q.y_label == c).sum(), 1) for c in range(K)]
    print("\n== 1) DETECTOR: recall theo lớp (Co-DETR val bị thổi phồng vì đã thấy val)\n" + R.round(3).to_string(index=False), flush=True)
    # 2) phân loại
    O = pd.read_csv(WORK / "stage4" / "oof_t90_flat_allR_an.csv"); y = O.Y.to_numpy(int); lab = y < K
    srcs = {}
    for t in ("v5", "v6"):
        J = O[[f"{t}_{c}" for c in range(K)]].to_numpy(); srcs[f"{t} OOF train"] = (J[lab] / J[lab].sum(1, keepdims=True), y[lab])
    for t, n in (("v5", "MS_bgC"), ("v6", "MS_bgC_t90_flat_allR_cw0")):
        f = WORK / "stage4" / f"pred_{n}.csv"
        if f.exists():
            d = pd.read_csv(f); v = d[(d.split == "val") & (d.y_label >= 0)]; srcs[f"{t} val"] = (cond(v), v.y_label.to_numpy(int))
    rows, comp = [], []
    for s, (Pc, yy) in srcs.items():
        for name in FOC:
            c = CLASSES.index(name); pos = yy == c
            if pos.sum() < 5:
                continue
            top = np.argsort(-Pc[:, c])[:50]; vc = pd.Series([CLASSES[i] for i in yy[top]]).value_counts()
            rows.append({"nguồn": s, "lớp": name, "n": int(pos.sum()), "AUC p(c) 1-vs-rest": roc_auc_score(pos, Pc[:, c]),
                         "p(c) tv ở lớp c %": 100 * np.median(Pc[pos, c]), "p(c) tv ở lớp khác %": 100 * np.median(Pc[~pos, c]),
                         "p(c) p90 ở lớp c %": 100 * np.percentile(Pc[pos, c], 90), f"đúng trong top-50 p(c)": int((yy[top] == c).sum())})
            comp.append({"nguồn": s, "lớp": name, "50 tế bào p(c) cao nhất thật ra là": " · ".join(f"{k} {v}" for k, v in vc.head(4).items())})
    print("\n== 2) PHÂN LOẠI: p(c | tế bào) trên tế bào CÓ NHÃN\n" + pd.DataFrame(rows).round(3).to_string(index=False), flush=True)
    print("\n" + pd.DataFrame(comp).to_string(index=False), flush=True)
    # 3) bản nộp
    d = pd.read_csv(WORK / "stage4" / "pred_MS_bgC_t90_flat_allR_cw0.csv"); te = d[(d.split == "test") & ~d.source_gt.astype(bool)].reset_index(drop=True)
    Pc = cond(te); rk = (-Pc).argsort(1).argsort(1) + 1; rows = []
    for name in ("ASCUS", "ASCH", "LSIL", "HSIL", "INFL"):
        c = CLASSES.index(name)
        rows.append({"lớp": name, "số tế bào": len(te), "hạng 1": int((rk[:, c] == 1).sum()), "hạng 2": int((rk[:, c] == 2).sum()),
                     "p(c) tv %": 100 * np.median(Pc[:, c]), "p(c) p99 %": 100 * np.percentile(Pc[:, c], 99), "p(c) max %": 100 * Pc[:, c].max(),
                     "số tế bào p(c) > 30%": int((Pc[:, c] > .3).sum())})
    print(f"\n== 3a) ẢNH FINAL ({te.image_filename.nunique()} ảnh, nút Co-DETR, v6): xác suất từng lớp\n" + pd.DataFrame(rows).round(2).to_string(index=False), flush=True)
    sub = None
    for f in (OUT / "best_v6" / "results_final.csv", Path("submission_best.csv")):
        if f.exists():
            sub = pd.read_csv(f); break
    if sub is not None:
        sub["cls"] = sub["class"].map(dict(enumerate(CLASSES))) if np.issubdtype(sub["class"].dtype, np.number) else sub["class"]
        s = sub.groupby("cls").conf.agg(n="size", conf_max="max", conf_p99=lambda x: np.percentile(x, 99), top100_tv=lambda x: np.median(np.sort(x)[-100:])).reindex(CLASSES)
        print("\n== 3b) FILE NỘP: các dòng theo lớp (mỗi tế bào ghi 8 lớp)\n" + s.to_string(float_format=lambda v: f"{v:.4f}"), flush=True)
    te["tien_to"] = te.image_filename.str.split("_").str[0]
    T = pd.DataFrame({f"p({n}) TB %": 100 * pd.Series(Pc[:, CLASSES.index(n)]).groupby(te.tien_to).mean() for n in ("ASCUS", "ASCH", "LSIL", "HSIL", "SCC", "INFL")})
    T.insert(0, "số ảnh", te.groupby("tien_to").image_filename.nunique())
    print("\n== 3c) p(c) trung bình theo TIỀN TỐ chẩn đoán slide trong tên ảnh FINAL (chỉ kiểm tra; pipeline không dùng)\n" + T.round(2).to_string(), flush=True)
    print("=== DONE", flush=True)


if __name__ == "__main__":
    main()
