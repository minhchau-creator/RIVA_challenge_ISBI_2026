"""HỢP NHẤT  (khung "Hợp nhất" của sơ đồ kiến trúc):  logit s′_c = logit s_c + w · (log q_c − TB_c log q_c),  w = 0,1.

  s_c  điểm lớp c của Co-DETR tại nút = điểm cao nhất của các box lớp c có tâm cách nút ≤ FUSE_PX (12 px)
  q_c  = p(lớp c | tế bào) của tầng 2 (khối hiệu chỉnh)
  w    chọn trên val; w = 0 trả lại đúng Co-DETR. Trừ TB_c để tầng 2 chỉ đổi THỨ TỰ giữa các lớp, không đẩy cả nút lên / xuống.
Sau đó mỗi nút ghi top-8 lớp (conf = s′_c), box 100 px, bỏ trùng cùng lớp trong 8 px -> dòng file nộp.
"""
import numpy as np
from scipy.spatial import cKDTree

from config import CLASSES, FUSE_PX
from stage3.submission import make_rows

N_CLS = len(CLASSES)
SUBMISSION_COLS = ["image_filename", "x", "y", "width", "height", "conf", "class"]


def codetr_class_scores(nodes, raw):
    """s (len(nodes), 8): nodes có RangeIndex; raw = box Co-DETR (image_filename, x, y, score, class), toạ độ hình học."""
    S = np.zeros((len(nodes), N_CLS)); raw_of = dict(tuple(raw.groupby("image_filename")))
    for name, g in nodes.groupby("image_filename"):
        r = raw_of.get(name)
        if r is None:
            continue
        tree = cKDTree(r[["x", "y"]].to_numpy()); score = r.score.to_numpy(); cls = r["class"].to_numpy().astype(int)
        for i, near in zip(g.index, tree.query_ball_point(g[["x", "y"]].to_numpy(), FUSE_PX)):
            for j in near:
                S[i, cls[j]] = max(S[i, cls[j]], score[j])
    return S


def fuse_scores(s, q, w):
    """s (N, 8) điểm Co-DETR; q (N, 8) p(c | tb) (chưa cần chuẩn hoá); w trọng số. -> s′ (N, 8) = sigmoid(logit s + w · (log q − TB))."""
    s = np.clip(s, 1e-4, 1 - 1e-4)
    q = q / np.clip(q.sum(1, keepdims=True), 1e-8, None)
    lq = np.log(q + 1e-8)
    lq = lq - np.log(np.exp(lq).sum(1, keepdims=True))                                 # log-softmax
    lq = lq - lq.mean(1, keepdims=True)                                               # trừ TB các lớp
    return 1 / (1 + np.exp(-(np.log(s) - np.log1p(-s) + w * lq)))


def submission_rows(nodes, s_fused, topk=8, box=100.0, dedup=8.0):
    """Mỗi nút: top-k lớp theo s′, box `box` px, bỏ trùng cùng lớp trong `dedup` px (conf = s′, không nhân det_score)."""
    return make_rows(nodes.reset_index(drop=True).assign(det_score=1.0), s_fused, topk, 1.0, box, 0.0, dedup)
