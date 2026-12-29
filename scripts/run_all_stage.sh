#!/bin/bash
# Chạy toàn bộ: stage 0 -> 1 -> 2 -> 3. Mỗi bước tự bỏ qua nếu đã có kết quả (chạy lại được sau khi ngắt).
# Chạy từ gốc repo:  nohup bash scripts/run_all_stage.sh > logs/run_all.log 2>&1 &
# DETECTOR=own: bản tự làm hoàn toàn (chỉ RT-DETR cho mọi split, hậu xử lý v8, final 0.17762)
REPO="$(cd "$(dirname "$0")/.." && pwd)"; set -e
[ "${DETECTOR:-codetr}" = own ] && export PART=A
bash "$REPO/scripts/stage0_prepare.sh"
bash "$REPO/scripts/stage1_detect.sh"
bash "$REPO/scripts/stage2_classify.sh"
bash "$REPO/scripts/stage3_postprocess.sh"
