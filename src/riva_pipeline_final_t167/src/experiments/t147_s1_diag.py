"""T147 · Chẩn đoán vì sao S1 (nút của pipeline + lớp của detector top1, t51 --codino top1cls --w 1) chỉ được 0.134 final trong khi
detector nộp thẳng được 0.209. Đo trên VAL (mAP chính thức) từng biến thể, thay MỘT yếu tố mỗi lần:
  A  detector nộp thẳng (box gốc, conf gốc)                                         — mốc
  B  nút + Q chuẩn hoá (tổng = 1) · det^1.25 · p_tb^1, gộp 16 px, dedup 8            — đúng như S1 đã nộp (đọc lại results_val.csv)
  C  nút + Q THÔ (điểm detector từng lớp, không chuẩn hoá), không α / γ / gộp / dedup — chỉ đổi box -> nút
  D  như C + gộp 16 px + dedup 8
  E  nút + Q chuẩn hoá · det^1.25, không gộp / dedup
Thêm độ phủ: % nút không có box detector trong FUSE_PX; % box detector (conf >= 0.05) không gần nút nào; số nút / ảnh theo split.
Chạy:  python -u src/experiments/t147_s1_diag.py
"""
# THƯ VIỆN
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage3"))
from config import WORK, OUT, ANN_DIR, FUSE_PX, CLASSES   # noqa: E402
from t51_submit import official_map, load_probs, make_rows, merge_groups   # noqa: E402

N = len(CLASSES); V6 = "MS_bgT1_t90_flat_allR_lgbmT1_mean"


# Lấy điểm từng lớp của detector quanh mỗi nút.
def q_raw(base, raw):
    Q = np.zeros((len(base), N)); by = dict(tuple(raw.groupby("image_filename")))
    for f, g in base.groupby("image_filename"):
        r = by.get(f)
        if r is None:
            continue
        tree = cKDTree(r[["x", "y"]].to_numpy()); sc = r.score.to_numpy(); cl = r["class"].to_numpy().astype(int)
        for i, nb in zip(g.index, tree.query_ball_point(g[["x", "y"]].to_numpy(), FUSE_PX)):
            for j in nb:
                Q[i, cl[j]] = max(Q[i, cl[j]], sc[j])
    return Q


# Tính mAP.
def m(df, gt):
    return official_map(df[["image_filename", "x", "y", "width", "height", "conf", "class"]], gt)["map"]


# Thử từng biến thể, mỗi lần đổi một yếu tố để tìm nguyên nhân.
def main():
    gt_all = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]
    raw = pd.read_csv(WORK / "raw_top1cls.csv")
    base, _ = load_probs([V6]); Q = q_raw(base, raw)
    val = (base.split == "val").to_numpy(); gt = gt_all[gt_all.image_filename.isin(set(base.image_filename[val]))]
    print(f"[t147] nút: {len(base)} | theo split: {base.split.value_counts().to_dict()} | ảnh val có nút {base[val].image_filename.nunique()}, GT val {gt.image_filename.nunique()} ảnh")
    for s in ("val", "test"):
        k = (base.split == s).to_numpy()
        if k.any():
            print(f"   {s}: {k.sum() / base[k].image_filename.nunique():.0f} nút / ảnh | nút KHÔNG có box detector trong {FUSE_PX} px: {(Q[k].sum(1) == 0).mean():.1%}")
    by = dict(tuple(base.groupby("image_filename"))); lost = tot = 0
    for f, r in raw[raw.score >= 0.05].groupby("image_filename"):
        g = by.get(f); tot += len(r)
        if g is None:
            lost += len(r); continue
        d, _ = cKDTree(g[["x", "y"]].to_numpy()).query(r[["x", "y"]].to_numpy()); lost += (d > FUSE_PX).sum()
    print(f"   box detector conf >= 0.05 KHÔNG có nút trong {FUSE_PX} px: {lost}/{tot} = {lost / max(tot, 1):.1%}")

    top = pd.read_csv(WORK / "top1_raw.csv"); tv = top[top.image_filename.isin(set(gt.image_filename))]
    tv = tv.sort_values("conf", ascending=False).groupby(["image_filename", "class"]).head(100)
    A = tv.assign(width=100.0, height=100.0); print(f"A detector nộp thẳng           : {m(A, gt):.4f}", flush=True)
    fb = OUT / "abl_S1_detcls" / "results_val.csv"
    if fb.exists():
        print(f"B S1 đã nộp (results_val.csv)  : {m(pd.read_csv(fb), gt):.4f}", flush=True)
    bv = base[val].reset_index(drop=True); Qv = Q[val]; bv1 = bv.assign(det_score=1.0)
    print(f"C nút + Q thô                  : {m(make_rows(bv1, Qv, 8, 1.0, 100), gt):.4f}", flush=True)
    keep, M = merge_groups(bv, 16)
    print(f"D nút + Q thô + gộp16 + dedup8 : {m(make_rows(bv1.iloc[keep].reset_index(drop=True), M @ Qv, 8, 1.0, 100, 0.0, 8), gt):.4f}", flush=True)
    s = Qv.sum(1, keepdims=True); Qn = np.divide(Qv, s, out=np.zeros_like(Qv), where=s > 0)
    print(f"E nút + Q chuẩn hoá · det^1.25 : {m(make_rows(bv, Qn, 8, 1.25, 100), gt):.4f}", flush=True)
    print("=== DONE t147", flush=True)


if __name__ == "__main__":
    main()
