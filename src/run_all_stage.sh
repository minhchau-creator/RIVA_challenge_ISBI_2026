#!/bin/bash
# Chạy toàn bộ bản cuối T167: stage 0 -> 1 -> 2 -> 3. Mỗi bước tự bỏ qua nếu đã có kết quả (chạy lại được sau khi ngắt).
#   stage 0: mask nhân CellposeSAM, bảng nhân, độ lệch nhãn
#   stage 1: định vị nhân (RT-DETR cho ảnh train, Co-DETR top-1 cho val / test / final)
#   stage 2: v5 (UNI2-h + LoRA, 5 fold) và các đặc trưng cố định
#   stage 3: học đầu-cuối + hợp nhất Co-DETR -> file nộp
# Chạy từ gốc repo:  nohup bash src/run_all_stage.sh > logs/run_all.log 2>&1 &
SRC="$(cd "$(dirname "$0")" && pwd)"; set -e
bash "$SRC/stage0/stage0_prepare.sh"
bash "$SRC/stage1/stage1_detect.sh"
bash "$SRC/stage2/stage2_classify.sh"
bash "$SRC/stage3/stage3_e2e_submit.sh"
