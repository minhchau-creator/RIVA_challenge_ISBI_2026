#!/bin/bash
# STAGE 1 · PHÁT HIỆN TẾ BÀO — mọi bước nằm trong stage1_detect.py (1A RT-DETR cho ảnh train, 1B Center-DETR cho val / test / final).
# Chạy từ gốc repo:  nohup bash src/riva_pipeline_3/best/stage1_detect.sh > logs/stage1.log 2>&1 &
#   chỉ RT-DETR: --part A · chỉ Center-DETR: --part B · bỏ hiệu chỉnh tâm: --no_refine · Center-DETR trên CPU: CODETR_DEVICE=cpu
source "$(dirname "$0")/_common.sh"; set -e
python -u "$BEST/stage1_detect.py" --part "${PART:-AB}" "$@"
