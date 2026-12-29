# riva_pipeline_3 — Tầng 1: định vị tâm tế bào

Chạy từ thư mục gốc dự án. Mọi đường dẫn đổi được bằng biến môi trường (xem `config.py`):
`RIVA_IMG_DIR`, `RIVA_FINAL_IMG_DIR`, `RIVA_ANN_DIR`, `RIVA_MASK_DIR`, `RIVA3_WORK`, `RIVA3_OUT`, `RIVA3_BIAS`.

## Quy ước toạ độ

- **Toạ độ nhãn**: toạ độ trong annotation và file nộp (float, không làm tròn).
- **Toạ độ hình học** `p = nhãn − b`: tâm pixel `(i, j)` nằm tại `(i + 0.5, j + 0.5)`. Trong hệ này lật/xoay là chính xác (`x' = 1024 − x`).
- `b` = trung bình (GT − tâm khối nhân CellposeSAM) trên train, đo bởi `t11_label_bias.py`. Đo được b ≈ (−0.25, −1.24) px: nhãn nằm hơi
  **phía trên** tâm nhân. Hướng lệch này được xác nhận độc lập (trọng tâm kênh hematoxylin quanh GT nằm phía dưới GT). Nếu lật dọc mà không bỏ b,
  nhãn sau lật lệch ≈ 2.5 px, gần bằng toàn bộ biên 2.6 px của IoU 0.95.
- Mọi bước bên trong tầng 1 (detector, gộp, hiệu chỉnh, TTA) dùng toạ độ hình học. Các file `raw_*.csv`, `fused.csv`, `cells.csv`, `nodes.csv`
  đều ở toạ độ hình học. Chỉ `t19_eval_loc.py` (và tầng 5 khi ghi file nộp) mới đổi về toạ độ nhãn.

## Thứ tự chạy

| Bước | Lệnh | Kết quả (`$RIVA3_WORK`) |
|---|---|---|
| 0 | `python src/geom.py` | tự kiểm tra crop dưới pixel + lật/xoay |
| 1 | `python src/t10_nuclei.py` | `nuclei.csv`, `nuclei_area_range.json` |
| 2 | `python src/t11_label_bias.py` | `label_bias.json` |
| 3 | `python src/t12_det_data.py --box 50` | `det_yolo/` (RT-DETR), `det_coco/` (Co-DINO, 1 lớp và 8 lớp) |
| 4a | `python src/t13_rtdetr.py init` | `det_runs/rtdetr_x_p2_init.pt` |
| 4b | `python -u src/t13_rtdetr.py train --epochs 150 --batch 8 --patience 40` | `det_runs/rtdetr_x_p2/weights/best.pt` |
| 4c | `python src/t13_rtdetr.py predict --splits train val test final` | `raw_rtdetr_x_p2.csv` |
| 5 | `t14_codino.py check / config / train / predict` (env riêng, xem docstring) | `raw_codino.csv`, `raw_codino8.csv` |
| 6 | `python src/t15_fuse.py --raw rtdetr_x_p2 [codino]` | `fused.csv` |
| 7 | `python -u src/t16_refiner.py --cells fused.csv --epochs 30` | `refiner/best.pt` |
| 8 | `python src/t17_refine.py --cells fused.csv --out cells.csv` | `cells.csv` |
| 9 | `python src/t18_match_nodes.py --cells cells.csv` | `nodes.csv` (đầu vào tầng 2) |
| đo | `python src/t19_eval_loc.py --cells raw_rtdetr_x_p2.csv fused.csv cells.csv --oracle` | bảng ablation định vị trên val |

Ablation điểm xuất phát / TTA: `t17_refine.py --no_model --out cells_nucstart.csv`, `t17_refine.py --no_tta --out cells_notta.csv`.
Ablation độ lệch nhãn: chạy lại từ bước 3 với `RIVA3_BIAS=0,0` (và `RIVA3_WORK` khác) rồi so bằng `t19_eval_loc.py`.

## Tầng 2–5

Cần thêm: `RIVA_UNI2_DIR` (thư mục có `pytorch_model.bin` của UNI2-h), `RIVA_STAINNET` (checkpoint StainNet RIVA),
`RIVA_METRICS_DIR` (bộ chấm chính thức). Đầu vào: `nodes.csv` của t18.

| Bước | Lệnh | Kết quả (`$RIVA3_WORK`) |
|---|---|---|
| 2.1 | `python -u src/t21_tokens.py` | `tokens/` token UNI2-h (3 crop) + crop 128 + hình thái của tế bào có nhãn |
| 3.1 | `python -u src/t32_stage3.py --epochs 15` | `stage3/fold{0..4}.pt`, `stage3/oof.csv` |
| 3.2 | `python -u src/t33_node_feats.py [--variants 0 1 2 3 4 5 6 7]` | `node_feats/<ảnh>.npz` cho mọi tế bào |
| 4.A | `python src/t41_propagate.py` | `stage4/pred_none.csv`, `stage4/pred_A.csv` |
| 4.B | `python -u src/t42_graph.py --model B --epochs 30` | `stage4/pred_B_s0.csv` |
| 4.C | `python -u src/t42_graph.py --model C --epochs 30 --seed 0` | `stage4/pred_C_s0.csv` (thêm seed 1, 2 để ensemble) |
| 5 | `python src/t51_submit.py --preds C_s0 B_s0 [--codino codino8]` | `$RIVA3_OUT/t51_submit/results*.csv` |

So sánh tầng 4 (bảng Hình 2): chạy t51 riêng cho từng `--preds none`, `A`, `B_s0`, `C_s0`, `C_s0 B_s0` và đọc `val_map` trong `best.json`;
macro-F1 / acc tế bào khác số đông in ra trong log t41 / t42.
Thử code trên máy yếu: `--backbone tiny --device cpu --limit_images N` (t21, t33), `--device cpu --epochs 1 --n_batches 2 --n_per_class 4 --no_pretrained` (t32).

## Ghi chú thiết kế

- Detector: ảnh gốc, không chuẩn hoá màu; chỉ lật ngang + lật dọc; tắt mosaic / mixup / HSV / scale / translate / degrees; box nhãn 50 px
  giữ tâm (sát mép thu nhỏ đối xứng). RT-DETR không có NMS (1 query = 1 dự đoán); Co-DINO: NMS nếu có thì IoU ≥ 0.7. Ngưỡng conf 0.001.
- RT-DETR-X + P2: `rtdetr-x-p2.yaml`; `init` chuyển 84.5 % tham số từ `rtdetr-x.pt` (backbone, FPN, PAN, decoder trừ `input_proj` mức P2 và đầu lớp).
- Co-DINO cần mmdet 3.x + mmcv 2.x có op CUDA. Nếu `t14_codino.py check` không qua được trên server, chỉ dùng RT-DETR (`t15_fuse.py --raw rtdetr_x_p2`).
- Gộp detector không dùng mask nhân. Mask nhân chỉ dùng cho điểm xuất phát và kênh vào của bộ hiệu chỉnh.
