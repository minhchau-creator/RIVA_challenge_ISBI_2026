"""TẦNG 1 · BƯỚC CUỐI: GẮN NHÃN BÁC SĨ VÀO CÁC ĐIỂM DETECTOR -> bảng điểm kèm nhãn (nodes.csv) cho tầng 2.

Vào:  <WORK>/<cells>  (cells_top1.csv của Co-DETR hoặc fused.csv của RT-DETR): image_filename, x, y, det_score
Ra:   <WORK>/<out>    (nodes_top1.csv hoặc nodes.csv), mỗi dòng một điểm:
        node_id, image_filename, split, fold, x, y, det_score, y_label, source, match_dist
      <OUT>/attach_labels/summary.csv: tỉ lệ nhãn bác sĩ được detector tìm thấy (recall), theo lớp và split.

Quy tắc:
  - Ghép một-một điểm detector với nhãn bác sĩ (thuật toán Hungarian), chỉ nhận cặp cách nhau <= 15 px, trong toạ độ hình học.
    Điểm ghép được nhận lớp của nhãn (y_label); điểm không ghép được có y_label = -1.
  - Nhãn bác sĩ mà detector bỏ sót được thêm vào thành dòng mới: source = "gt_added", det_score = 0.
  - Cột fold lấy từ stage0/fold_assignment.py: ảnh train 0..4, ảnh val -1, ảnh không có nhãn (test / final) -2.

Chạy:  python src/stage1/attach_labels_to_points.py --cells cells_top1.csv --out nodes_top1.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from config import WORK, OUT, MATCH_PX, CLASSES, load_annotations, to_geom
from stage0.fold_assignment import assign_folds

OUTPUT_COLUMNS = ["node_id", "image_filename", "split", "fold", "x", "y", "det_score", "y_label", "source", "match_dist"]


def match_detections_to_labels(label_xy, label_class, detection_xy):
    """Ghép một-một điểm detector với nhãn bác sĩ của một ảnh (cặp cách nhau <= MATCH_PX).
    Trả: lớp của từng detection (-1 = không ghép), khoảng cách ghép (NaN = không ghép), và mảng đánh dấu nhãn nào đã được ghép."""
    detection_class = np.full(len(detection_xy), -1)
    detection_distance = np.full(len(detection_xy), np.nan)
    label_found = np.zeros(len(label_xy), bool)
    if len(label_xy) == 0 or len(detection_xy) == 0:
        return detection_class, detection_distance, label_found

    distance = np.linalg.norm(label_xy[:, None] - detection_xy[None], axis=2)          # (số nhãn, số detection)
    cost = np.where(distance <= MATCH_PX, distance, 1e6)                                # cặp quá xa: chi phí rất lớn
    label_index, detection_index = linear_sum_assignment(cost)
    close_enough = distance[label_index, detection_index] <= MATCH_PX
    label_index, detection_index = label_index[close_enough], detection_index[close_enough]

    detection_class[detection_index] = label_class[label_index]
    detection_distance[detection_index] = distance[label_index, detection_index]
    label_found[label_index] = True
    return detection_class, detection_distance, label_found


def build_nodes(cells, annotations):
    """Ghép từng ảnh rồi gộp lại. Trả (bảng nút, bảng recall: mỗi nhãn bác sĩ một dòng split / lớp / có được tìm thấy)."""
    fold_of_image = assign_folds(annotations)
    split_of_image = dict(zip(annotations.image_filename, annotations.split))
    labels_of_image = dict(tuple(annotations.groupby("image_filename")))
    cells_of_image = dict(tuple(cells.groupby("image_filename")))

    node_tables, recall_rows = [], []
    for image_name in sorted(set(cells.image_filename) | set(annotations.image_filename)):
        image_cells = cells_of_image.get(image_name, cells.iloc[:0])
        detection_xy = image_cells[["x", "y"]].to_numpy()
        missed_labels = None

        if image_name in labels_of_image:                                              # ảnh có nhãn bác sĩ (train / val)
            labels = labels_of_image[image_name]
            label_xy = to_geom(labels[["x", "y"]].to_numpy())
            label_class = labels["class"].to_numpy()
            detection_class, detection_distance, label_found = match_detections_to_labels(label_xy, label_class, detection_xy)
            missed = ~label_found
            missed_labels = pd.DataFrame(dict(x=label_xy[missed, 0], y=label_xy[missed, 1], det_score=0.0,
                                              y_label=label_class[missed], source="gt_added", match_dist=np.nan))
            recall_rows.append(pd.DataFrame(dict(split=split_of_image[image_name], cls=label_class, hit=label_found)))
        else:                                                                          # ảnh không có nhãn (test / final)
            detection_class = np.full(len(detection_xy), -1)
            detection_distance = np.full(len(detection_xy), np.nan)

        detections = pd.DataFrame(dict(x=detection_xy[:, 0], y=detection_xy[:, 1], det_score=image_cells.det_score.to_numpy(),
                                       y_label=detection_class, source="det", match_dist=detection_distance))
        image_nodes = pd.concat([detections, missed_labels], ignore_index=True) if missed_labels is not None else detections
        image_nodes["image_filename"] = image_name
        image_nodes["split"] = split_of_image.get(image_name, "test")
        image_nodes["fold"] = fold_of_image.get(image_name, -2)
        node_tables.append(image_nodes)

    nodes = pd.concat(node_tables, ignore_index=True)
    nodes.insert(0, "node_id", np.arange(len(nodes)))
    return nodes[OUTPUT_COLUMNS], pd.concat(recall_rows)


def report_recall(nodes, recall):
    """Ghi và in recall theo lớp (train, val), cùng số nút."""
    table = recall.groupby(["split", "cls"]).hit.agg(n_gt="size", recall="mean").reset_index()
    table["label"] = table.cls.map(dict(enumerate(CLASSES)))
    out_dir = OUT / "attach_labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "summary.csv", index=False)
    print(table.pivot(index="label", columns="split", values="recall").round(3).to_string())

    detections = nodes[nodes.source == "det"]
    n_added = int((nodes.source == "gt_added").sum())
    print(f"\n{nodes.image_filename.nunique()} ảnh | node {len(nodes)} (detection {len(detections)}, GT thêm {n_added}) | "
          f"y = -1: {np.mean(detections.y_label < 0):.1%} số detection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", default="cells.csv", help="file điểm detector trong WORK (cells_top1.csv hoặc fused.csv)")
    parser.add_argument("--out", default="nodes.csv", help="file nút ghi ra trong WORK")
    args = parser.parse_args()

    nodes, recall = build_nodes(pd.read_csv(WORK / args.cells), load_annotations())
    nodes.to_csv(WORK / args.out, index=False, float_format="%.6f")
    report_recall(nodes, recall)
    print("số ảnh mỗi fold:", nodes.groupby("fold").image_filename.nunique().to_dict(), "->", WORK / args.out)
