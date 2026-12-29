# Pipeline ver1 — mỗi block một file

Chạy từ gốc repo, ví dụ `python src/s01_preprocess.py`.
Mỗi file tự in kết quả và lưu hình/bảng vào `outputs/pipeline_ver1/<tên block>/`; cache lớn nằm ở `preprocessed_data/pipeline_ver1/`.

| File | Block trong sơ đồ | Việc làm |
|---|---|---|
| `config.py` | (dùng chung) | đường dẫn, hằng số, đọc annotation |
| `s01_preprocess.py` | Tiền xử lý | StainNet RIVA + 8 biến thể flip/xoay (ảnh và toạ độ) |
| `s02_detector.py` | RT-DETR | `prepare` dựng dataset YOLO, `train`, `predict` -> `detections.csv` |
| `s03_match_gt.py` | Match Hungarian | khớp detection–GT (<15 px), `y=-1`, thêm GT bị sót, chia 5 fold theo ảnh -> `nodes.csv` |
| `s04_crops.py` | Crop hẹp / rộng | crop 100 và 300, pad trắng, mask token |
| `s05_backbone.py` | Backbone | UNI freeze, fp16, token 7x7 |
| `s06_extract_tokens.py` | (cache giai đoạn 1) | token của tế bào có nhãn (nhãn hiếm: 8 biến thể) |
| `s07_stage1_encoder.py` | Giai đoạn 1 | cross-attention + MLP phụ, 5-fold, sampler cân bằng nhãn, xác suất out-of-fold |
| `s08_node_features.py` | Node feature (cache) | [embedding backbone ‖ xác suất OOF] cho mọi node |
| `s09_graph.py` | Đồ thị kNN | k=8, cạnh = khoảng cách + hướng |
| `s10_gnn_models.py` | 5 biến thể GNN | none, GCN, GraphSAGE, GATv2, EdgeConv |
| `s11_stage2_train.py` | Giai đoạn 2 | sampler theo ảnh, focal, giữ 25% NILM, 5-fold + hold-out |
| `s12_postprocess.py` | Hậu xử lý | conf = det_score×p(lớp), NILM + log 4, CSV nộp bài, overlay, chấm điểm |
| `run_inference.py` | Cả pipeline | 1 ảnh -> overlay + CSV |

## Thứ tự chạy đầy đủ
```
python src/s02_detector.py prepare
python src/s02_detector.py train --epochs 30 --imgsz 640 --batch 4   # ~5 phút/epoch ở batch 2
python src/s02_detector.py predict --splits train val test --conf 0.05
python src/s03_match_gt.py --source rtdetr
python src/s06_extract_tokens.py
python src/s07_stage1_encoder.py --epochs 8
python src/s08_node_features.py                 # nặng nhất (1-3 giờ), chạy lại được
python src/s11_stage2_train.py --all --epochs 30
python src/s12_postprocess.py --gnn gatv2
python src/run_inference.py --image ASCH_1_1.png --gnn gatv2
```
Chưa có RT-DETR đã huấn luyện thì thay `--source rtdetr` bằng `--source cellpose` ở `s03` (dùng tâm nhân từ `RIVA_mask` làm detection) để chạy thử các bước sau.
Thử nhanh trên subset: thêm `--limit_images 40`, `--nodes_csv nodes_limit.csv`, `--out_name ...` (xem docstring từng file).

## Lưu ý
- Train/val chính thức: ảnh `val` là hold-out (fold = -1), 5 fold chia theo ảnh trên tập train; giai đoạn 2 dùng đúng các fold đó.
- Node `y = -1` (detection không khớp GT) là ngữ cảnh trong đồ thị, bị loại khỏi loss; lúc suy luận chỉ lọc bằng `conf` (không có lớp background).
- Backbone luôn freeze; GPU 4 GB đủ cho UNI fp16 (~0.8 GB).

## Chạy trên server (đường dẫn khác máy local)
`config.py` đọc các biến môi trường sau (không đặt thì dùng đường dẫn mặc định ở máy local):
`RIVA_IMG_DIR`, `RIVA_ANN_DIR`, `RIVA_MASK_DIR`, `RIVA_STAINNET`, `RIVA_UNI_DIR`, `RIVA_WORK`, `RIVA_OUT`.

## Các block thí nghiệm bổ sung (s13 đến s17) và bộ chấm chính thức
| File | Việc làm |
|---|---|
| `s13_visualize_graph.py` | vẽ đồ thị kNN của một ảnh, thống kê cạnh (trùng lặp, độ đồng nhãn), so đúng/sai các GNN |
| `s14_neighbor_label_test.py` | ngữ cảnh bằng nhãn thật có chứa thông tin không (oracle) |
| `s15_context_fusion_test.py` | gộp ngữ cảnh bằng xác suất dự đoán (không phải nhãn thật) |
| `s16_feature_probe.py` | so backbone (UNI, UNI2-h) và cách trích đặc trưng bằng linear probe; in precision/recall/F1 từng nhãn |
| `s17_challenge_metric.py` | chấm bằng đúng bộ chấm chính thức của RIVA (COCO mAP@[.5:.95]) trên val, quét tham số hậu xử lý, kiểm tra độ nhạy |

`riva_metrics/` là bản sao nguyên văn thư mục `metrics/` và `examples/` của repo chính thức
https://github.com/LIA-DiTella/RIVA-CCC-ISBI2026 (commit ghi trong `riva_metrics/SOURCE.txt`). Cần `torchmetrics` và `pycocotools`.
Chạy ở server: đặt `RIVA_METRICS_DIR` trỏ tới thư mục chứa gói `metrics/` nếu `riva_metrics/` không nằm cạnh `src/`.

## Đo val và nộp final (thêm 28/12/2026)
| File | Việc làm |
|---|---|
| `s23_val_final.py` | chạy trọn ver1 trên 131 ảnh val + 69 ảnh final (CPU chạy được), đối chiếu macro-F1 với log cũ, ghi logits |
| `s24_score_submit.py` | từ logits: chấm val bằng bộ chấm chính thức cho mọi GNN, ghi file nộp final |
| `s25_plot_training.py` | vẽ đồ thị loss từ log → `results/do_thi_huan_luyen.png`; giải thích đầy đủ ở `GIAI_THICH.md` |

Đặt logits vào `results/s23_val_final/` rồi chạy `python src/s24_score_submit.py`.
