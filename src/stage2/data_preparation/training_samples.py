"""BẢNG MẪU HUẤN LUYỆN CHO v5 (UNI2-h + LoRA + head 9 lớp có lớp nền).

Vào:  nhãn bác sĩ (train.csv, val.csv) và nodes.csv (điểm detector RT-DETR trên ảnh train, từ stage 1).
Ra:   bảng mẫu, mỗi dòng là một điểm sẽ được cắt crop 224:
        gid             ≥ 0: mẫu GT (nhãn bác sĩ);  −1: mẫu nền;  −2: mẫu mềm
        image_filename, x, y   ảnh và toạ độ hình học của điểm
        label           lớp 0..7 (mẫu nền: −1)
        fold            fold theo slide (ảnh val: −1)
        det_score       điểm detector (mẫu GT: 1)
        q               độ tin "đây là tế bào lớp label": GT = 1, nền = 0, mẫu mềm = IoU giữa hai box 100 px

Ba loại mẫu:
  GT   : mọi nhãn bác sĩ.
  Nền  : điểm detector cách mọi nhãn > 33 px (detector đặt sai); bốc ngẫu nhiên, điểm det_score cao được bốc nhiều hơn.
  Mềm  : điểm detector cách nhãn ≤ 33 px (đặt hơi lệch); lấy lớp của nhãn đó, q = IoU.
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from config import WORK, SEED, load_annotations, to_geom
from stage0.fold_assignment import assign_folds

BOX_PX = 100.0          # cạnh box cố định của bộ chấm RIVA

# chỉ có nhánh rt-detr dùng 
def box_iou(dx, dy, box=BOX_PX):
    """IoU của hai box vuông cạnh `box` có tâm lệch nhau (dx, dy)."""
    overlap = np.clip(box - np.abs(dx), 0, None) * np.clip(box - np.abs(dy), 0, None)
    return overlap / (2 * box * box - overlap)


def ground_truth_samples():
    """Mẫu GT: mọi nhãn bác sĩ (train + val), đổi sang toạ độ hình học, q = 1."""
    annotations = load_annotations().reset_index(drop=True)
    fold_of_image = assign_folds(annotations)
    xy = to_geom(annotations[["x", "y"]].to_numpy())

    return pd.DataFrame(dict(
        gid=np.arange(len(annotations)),
        image_filename=annotations.image_filename,
        x=xy[:, 0], y=xy[:, 1],
        label=annotations["class"].astype(int),
        fold=annotations.image_filename.map(fold_of_image).astype(int),
        det_score=1.0,
        q=1.0,
    ))


def find_nearest_label(detections, gt):
    """Với mỗi điểm detector, tìm nhãn bác sĩ gần nhất trong cùng ảnh.
    Trả: khoảng cách tới nhãn đó, và vị trí dòng của nhãn đó trong bảng gt."""
    distance = np.full(len(detections), np.inf)
    gt_row = np.zeros(len(detections), np.int64)

    label_xy = {name: group[["x", "y"]].to_numpy() for name, group in gt.groupby("image_filename")}
    label_rows = gt.groupby("image_filename").indices
    detection_xy = detections[["x", "y"]].to_numpy()

    for name, rows in detections.groupby("image_filename").indices.items():
        distance[rows], nearest = cKDTree(label_xy[name]).query(detection_xy[rows])
        gt_row[rows] = label_rows[name][nearest]

    return distance, gt_row


def background_samples(detections, distance, gt, negative_ratio, far_px):
    """Mẫu nền: điểm detector cách mọi nhãn > far_px. Số mẫu = negative_ratio × số nhãn GT."""
    pool = detections[distance > far_px]
    n_samples = min(len(pool), int(round(negative_ratio * len(gt))))

    # Điểm det_score cao (detector tự tin mà vẫn sai) được bốc nhiều hơn.
    weight = pool.det_score.clip(lower=1e-4).to_numpy()
    weight = weight / weight.sum()
    chosen = pool.iloc[np.random.default_rng(SEED).choice(len(pool), n_samples, replace=False, p=weight)]

    print(f"mẫu âm: {n_samples} / {len(pool)} detection nền thật (> {far_px:g} px; det_score trung vị {chosen.det_score.median():.3f})")
    return pd.DataFrame(dict(
        gid=-1,
        image_filename=chosen.image_filename, x=chosen.x, y=chosen.y,
        label=-1,
        fold=chosen.image_filename.map(dict(zip(gt.image_filename, gt.fold))).astype(int),
        det_score=chosen.det_score,
        q=0.0,
    ))


def soft_samples(detections, distance, gt_row, gt, soft_px):
    """Mẫu mềm: điểm detector cách nhãn ≤ soft_px. Lấy lớp của nhãn gần nhất, q = IoU của hai box 100 px."""
    is_near = distance <= soft_px
    near, nearest_label = detections[is_near], gt.iloc[gt_row[is_near]]

    q = box_iou(near.x.to_numpy() - nearest_label.x.to_numpy(), near.y.to_numpy() - nearest_label.y.to_numpy())

    print(f"mẫu dương mềm: {is_near.sum()} detection <= {soft_px:g} px quanh GT (IoU trung vị {np.median(q):.3f}, p10 {np.quantile(q, .1):.3f})")
    return pd.DataFrame(dict(
        gid=-2,
        image_filename=near.image_filename.to_numpy(), x=near.x.to_numpy(), y=near.y.to_numpy(),
        label=nearest_label.label.to_numpy(),
        fold=nearest_label.fold.to_numpy(),
        det_score=near.det_score.to_numpy(),
        q=q,
    ))


def build_training_samples(nodes_file="nodes.csv", negative_ratio=1.0, far_px=33.0, soft_px=33.0):
    """Bảng mẫu = mẫu GT + mẫu nền + mẫu mềm. negative_ratio = 0 thì chỉ có mẫu GT."""
    gt = ground_truth_samples()
    if negative_ratio <= 0:
        return gt

    nodes = pd.read_csv(WORK / nodes_file)
    detections = nodes[(nodes.source == "det") & nodes.image_filename.isin(set(gt.image_filename))].reset_index(drop=True)
    distance, gt_row = find_nearest_label(detections, gt)

    background = background_samples(detections, distance, gt, negative_ratio, far_px)
    soft = soft_samples(detections, distance, gt_row, gt, soft_px)
    return pd.concat([gt, background, soft], ignore_index=True)


def sampling_weights(samples, soft_weight=1.0, n_classes=8):
    """Trọng số lấy mẫu của từng dòng. Mỗi lớp: tổng trọng số mẫu mềm = soft_weight × tổng trọng số mẫu GT."""
    weight = np.ones(len(samples))

    for c in range(n_classes):
        is_gt = (samples.label == c) & (samples.gid >= 0)
        is_soft = (samples.label == c) & (samples.gid == -2)
        if is_soft.any():
            weight[is_soft.to_numpy()] = soft_weight * is_gt.sum() / is_soft.sum()

    return weight
