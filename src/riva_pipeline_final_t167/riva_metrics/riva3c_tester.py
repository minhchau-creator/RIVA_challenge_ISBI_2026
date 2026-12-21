import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision
import pandas as pd

class RIVA3C_Tester:
    @staticmethod
    def df_to_tm(preds_df: pd.DataFrame, gts_df: pd.DataFrame):
        """
        Converts prediction and ground-truth DataFrames into TorchMetrics-compatible
        detection lists for mean Average Precision (mAP) evaluation.

        Expects:
        - preds_df: a pandas DataFrame containing model predictions with columns:
            [class, conf, x, y, width, height, image_filename]
            where (x, y) represent the center coordinates of the predicted bounding box.
        - gts_df: a pandas DataFrame containing ground-truth annotations with columns:
            [class, x, y, width, height, image_filename]
            where (x, y) represent the center coordinates of the ground-truth bounding box.

        Notes:
        - Both DataFrames must contain detections for the same set of images.
        - Each (x, y, width, height) is assumed to be expressed in the same scale
          (e.g., pixel or normalized units).

        Returns:
        - preds_list: a list of dictionaries, each containing an image's predicted detections
          in the format expected by `torchmetrics.detection.mean_ap.MeanAveragePrecision`.
        - gts_list: a list of dictionaries, each containing an image's ground-truth
          bounding boxes in the same format.
        """

        imgs = sorted(set(gts_df["image_filename"]).union(set(preds_df["image_filename"])))

        preds_list, targets_list = [], []
        for img in imgs:
            gp = preds_df[preds_df.image_filename == img]
            gg = gts_df[gts_df.image_filename == img]

            # No detections found for img
            if len(gp) == 0:
                preds_list.append({
                    "boxes":  torch.zeros((0, 4), dtype=torch.float32),
                    "scores": torch.zeros((0,), dtype=torch.float32),
                    "labels": torch.zeros((0,), dtype=torch.int64),
                })
            else:
                preds_list.append({
                    "boxes":  torch.tensor(gp[["x","y","width","height"]].to_numpy(float), dtype=torch.float32),
                    "scores": torch.tensor(gp["conf"].to_numpy(float), dtype=torch.float32),
                    "labels": torch.tensor(gp["class"].astype(int).to_numpy(), dtype=torch.int64),
                })
            # Penalizes detections for images NOT in provided set
            if len(gg) == 0:
                targets_list.append({
                    "boxes":  torch.zeros((0, 4), dtype=torch.float32),
                    "labels": torch.zeros((0,), dtype=torch.int64),
                })
            else:
                targets_list.append({
                    "boxes":  torch.tensor(gg[["x","y","width","height"]].to_numpy(float), dtype=torch.float32),
                    "labels": torch.tensor(gg["class"].astype(int).to_numpy(), dtype=torch.int64),
                })

        return preds_list, targets_list
    @staticmethod
    def compute_mAP(preds_df: pd.DataFrame, gts_df: pd.DataFrame, box_format="cxcywh", iou_thresholds=None, max_detection_thresholds=None, class_metrics=False):
        """
        Computes the Mean Average Precision (mAP) between model predictions and ground truth annotations.

        Expects:
        - preds_df: a pandas DataFrame containing model predictions with the following columns:
            [class, conf, x, y, width, height, image_filename]
            where (x, y) represent the bounding box center, and width/height its size.
        - gts_df: a pandas DataFrame containing ground truth annotations with the following columns:
            [class, x, y, width, height, image_filename]
            where (x, y) represent the bounding box center, and width/height its size.

        Optional parameters (used for metric calculation through torchmetrics API):
        - box_format: string indicating the bounding box format. Defaults to "cxcywh"
          (center x, center y, width, height). Can also be "xyxy" or "xywh".
        - iou_thresholds: optional list or tensor of IoU thresholds to evaluate
          (e.g., torch.arange(0.5, 0.95, 0.05) for COCO-style evaluation).
        - max_detection_thresholds: optional list specifying the maximum number of detections
          per image (e.g., [1, 10, 100] as in COCO).

        Notes:
        - The DataFrames must include all predictions and ground truths for every image in the evaluation set.
        - Each (x, y, width, height) is assumed to be in the same scale (e.g., pixels or normalized values).

        Returns:
        - results: a dictionary containing the computed mAP metrics at various IoU thresholds,
          as returned by `torchmetrics.detection.mean_ap.MeanAveragePrecision.compute()`.
        """
            
        preds_list, gts_list = RIVA3C_Tester.df_to_tm(preds_df, gts_df)

        metric = MeanAveragePrecision(box_format=box_format, 
                                    iou_thresholds=iou_thresholds, 
                                    max_detection_thresholds=max_detection_thresholds,
                                    class_metrics=class_metrics)

        metric.update(preds_list, gts_list)

        results = metric.compute()

        return results
    @staticmethod
    def eval_submission(preds_csv: str, gts_csv: str):
        """
        Evaluates a model submission by computing the mean Average Precision (mAP@0.50)
        between predicted and ground-truth bounding boxes.

        Expects:
        - preds_csv: path to a CSV file containing model predictions with columns:
            [class, conf, x, y, width, height, image_filename]
            where (x, y) are the bounding box centers and width/height represent box size.
        - gts_csv: path to a CSV file containing ground-truth annotations with columns:
            [class, x, y, width, height, image_filename]
            using the same coordinate and scale convention as preds_csv.

        Behavior:
        - Loads both CSV files into pandas DataFrames.
        - Calls `RIVA3C_Tester.compute_mAP()` to compute the detection performance metrics.
        - Returns the scalar mAP value at IoU threshold 0.50 (`map_50`), consistent with
          the COCO-style evaluation metric.

        Returns:
        - mAP_50: float representing the mean Average Precision at IoU=0.50.

        Raises:
        - FileNotFoundError: if either CSV file cannot be found or opened.
        """
        try:
            preds_df = pd.read_csv(preds_csv)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Preds file not found: {preds_csv}") from e

        try:
            gts_df = pd.read_csv(gts_csv)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Ground-truth file not found: {gts_csv}") from e
        
        res = RIVA3C_Tester.compute_mAP(preds_df, gts_df)
        return res["map"].item()
