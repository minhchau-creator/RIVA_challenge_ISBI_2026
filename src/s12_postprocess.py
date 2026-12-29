"""BLOCK 12 — Hậu xử lý -> submission: conf = det_score x p(lớp), cộng log(4) vào logit NILM (bù việc chỉ giữ 25% NILM trong loss),
lọc theo conf, xuất CSV đúng định dạng nộp bài + ảnh overlay; nếu có GT thì chấm điểm khớp một-một (< 15 px).

Chạy:  python src/s12_postprocess.py --gnn gatv2 --thr 0.05
Đầu vào:  outputs/pipeline_ver1/s11_stage2/<gnn>_holdout_pred.csv  (từ s11)
Kết quả:  outputs/pipeline_ver1/s12_postprocess/{submission_<gnn>.csv, eval_<gnn>.csv, overlay_*.png}
Cột submission: image_filename, x, y, width, height, conf, class   (class = id số của nhãn)
Hàm dùng ở run_inference:  logits_to_predictions(df_with_logits_and_det_score, nilm_mult, thr)
"""
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from sklearn.metrics import f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import OUT, MATCH_PX, NUM_CLASSES, NILM_ID, ID2CLASS, CROP_SMALL, load_annotations, load_image

LCOLS = [f"l{c}" for c in range(NUM_CLASSES)]


def logits_to_predictions(df, nilm_mult=4.0, thr=0.05, topk=1, det_pow=1.0, cls_pow=1.0, extra_col=None, extra_pow=1.0):
    """df có cột l0..l7 và det_score. Trả df với cột class, p_class, conf (đã lọc conf >= thr).
    topk > 1: mỗi detection xuất thêm các nhãn xếp hạng 2, 3, ... với conf = det_score x xác suất của nhãn đó.
    (mAP tính riêng từng nhãn nên việc đưa thêm nhãn ứng viên thường tăng mAP; đã kiểm chứng bằng bộ chấm chính thức)."""
    lg = df[LCOLS].to_numpy().copy()
    lg[:, NILM_ID] += np.log(nilm_mult)                    # bù việc chỉ giữ 25% NILM trong loss
    p = softmax(lg, axis=1)
    order = np.argsort(-p, axis=1)
    parts = []
    for k in range(min(topk, NUM_CLASSES)):
        o = df.copy()
        o["class"] = order[:, k]; o["p_class"] = p[np.arange(len(p)), order[:, k]]; o["conf"] = (o.det_score ** det_pow) * (o.p_class ** cls_pow)
        if extra_col is not None:                           # hệ số nhân thêm, ví dụ P(có nhãn) từ s18
            o["conf"] = o["conf"] * (o[extra_col] ** extra_pow)
        parts.append(o)
    out = pd.concat(parts, ignore_index=True)
    return out[out.conf >= thr].reset_index(drop=True)


def to_submission(pred, box_size=CROP_SMALL):
    """box_size: cạnh hộp xuất ra. Nhãn gốc là hộp 100x100; một bài báo về RIVA đề xuất 101.5 để hấp thụ sai lệch tâm vài pixel."""
    s = pred[["image_filename", "x", "y"]].copy()
    s["width"] = box_size; s["height"] = box_size
    s["conf"] = pred.conf.round(4); s["class"] = pred["class"].astype(int)
    return s


def evaluate(pred, ann):
    """Khớp một-một dự đoán với GT (< 15 px) trong từng ảnh. GT không có dự đoán khớp tính là sai (nhãn dự đoán = -1)."""
    y_true, y_pred = [], []
    for f, g in ann.groupby("image_filename"):
        p = pred[pred.image_filename == f]
        gcls = g["class"].to_numpy(); matched = np.zeros(len(g), bool)
        if len(p):
            D = np.linalg.norm(g[["x", "y"]].to_numpy()[:, None] - p[["x", "y"]].to_numpy()[None], axis=2)
            gi, pi = linear_sum_assignment(np.where(D <= MATCH_PX, D, 1e6))
            for i, j in zip(gi, pi):
                if D[i, j] <= MATCH_PX:
                    y_true.append(int(gcls[i])); y_pred.append(int(p["class"].iloc[j])); matched[i] = True
        y_true += [int(c) for c in gcls[~matched]]; y_pred += [-1] * int((~matched).sum())
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    m = y_pred >= 0
    return dict(n_gt=len(y_true), n_pred=len(pred), matched=int(m.sum()),
                det_recall=m.mean(), det_precision=m.sum() / max(1, len(pred)),
                cls_acc_on_matched=float((y_true[m] == y_pred[m]).mean()) if m.any() else 0.0,
                macro_f1_over_gt=float(f1_score(y_true, y_pred, labels=range(NUM_CLASSES), average="macro", zero_division=0)))


def draw_overlay(f, pred, path, img=None):
    g = pred[pred.image_filename == f]
    plt.figure(figsize=(10, 10)); plt.imshow(img if img is not None else load_image(f))
    cmap = plt.get_cmap("tab10")
    for c, grp in g.groupby("class"):
        plt.scatter(grp.x, grp.y, s=60, facecolors="none", edgecolors=cmap(c), linewidths=1.8, label=ID2CLASS[c])
    plt.legend(fontsize=8); plt.title(f"{f}: {len(g)} tế bào dự đoán"); plt.axis("off")
    plt.savefig(path, dpi=80, bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gnn", default="gatv2")
    ap.add_argument("--thr", type=float, default=0.05)
    ap.add_argument("--nilm_mult", type=float, default=4.0)
    ap.add_argument("--topk_classes", type=int, default=1, help="số nhãn ứng viên xuất cho mỗi detection (tăng thường có lợi cho mAP)")
    ap.add_argument("--n_overlay", type=int, default=2)
    a = ap.parse_args()
    d = OUT / "s12_postprocess"; d.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(OUT / "s11_stage2" / f"{a.gnn}_holdout_pred.csv")
    df = df[df.gt_added == 0]                                      # bỏ node GT thêm vào (lúc suy luận thật không có)
    pred = logits_to_predictions(df, a.nilm_mult, a.thr, a.topk_classes)
    sub = to_submission(pred); sub.to_csv(d / f"submission_{a.gnn}.csv", index=False)
    ann = load_annotations(); ann = ann[ann.image_filename.isin(df.image_filename.unique())]
    ev = evaluate(pred, ann)
    pd.DataFrame([ev]).to_csv(d / f"eval_{a.gnn}.csv", index=False)
    print(f"{len(sub)} dự đoán / {ev['n_gt']} GT trên {df.image_filename.nunique()} ảnh hold-out (thr={a.thr}, NILM x{a.nilm_mult})")
    for k, v in ev.items(): print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    for f in sorted(df.image_filename.unique())[:a.n_overlay]:
        draw_overlay(f, pred, d / f"overlay_{f[:-4]}.png")
    print("Đã lưu", d)
