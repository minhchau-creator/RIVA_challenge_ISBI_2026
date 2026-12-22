#!/bin/bash
# STAGE 3 · HỌC ĐẦU-CUỐI + FILE NỘP (mô hình cuối T167).
#   Train MỘT vòng lặp / MỘT optimizer: UNI2-h + LoRA -> head v5 -> khối hiệu chỉnh, trên mọi ảnh train (1500 bước).
#   Hợp nhất với Co-DETR: logit s'_c = logit s_c + w · (log q_c − TB), w = 0.1 -> top-8 nhãn, bỏ trùng 8 px -> results_final.csv.
#   Đóng gói thành MỘT file model t167_cervix_e2e_w01.pt rồi chạy lại từ ảnh để kiểm tra.
# GPU ~3–4 giờ (2080 Ti 11 GB). Muốn chạy thử nhanh: SMOKE=1.
# Chạy từ gốc repo:  nohup bash src/stage3/stage3_e2e_submit.sh > logs/stage3.log 2>&1 &
source "$(dirname "$0")/../_common.sh"; set -e
bash "$SRC/experiments/run_t167_full.sh"
step "DONE STAGE 3 -> file nộp: $RIVA3_OUT/E2E_T167_FULL_w0.1/results_final.csv"
