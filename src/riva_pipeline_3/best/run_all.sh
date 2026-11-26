#!/bin/bash
# Chạy toàn bộ: stage 0 -> 1 -> 2 -> 3. Mỗi bước tự bỏ qua nếu đã có kết quả (chạy lại được sau khi ngắt).
# Chạy từ gốc repo:  nohup bash src/riva_pipeline_3/best/run_all.sh > logs/best_all.log 2>&1 &
D="$(cd "$(dirname "$0")" && pwd)"; set -e
# DETECTOR=own: bỏ stage 1B (Co-DETR), dùng RT-DETR cho mọi split (bản tự làm hoàn toàn, final 0.17762)
[ "${DETECTOR:-codetr}" = own ] && export PART=A
for s in stage0_prepare stage1_detect stage2_classify stage3_postprocess; do bash "$D/$s.sh"; done
