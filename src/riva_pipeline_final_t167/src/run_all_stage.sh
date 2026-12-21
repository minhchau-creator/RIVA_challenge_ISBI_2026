#!/bin/bash
# Chạy toàn bộ: stage 0 -> 1 -> 2 -> 3. Mỗi bước tự bỏ qua nếu đã có kết quả (chạy lại được sau khi ngắt).
# Chạy từ gốc repo:  nohup bash src/run_all_stage.sh > logs/run_all.log 2>&1 &
# DETECTOR=own: bản tự làm hoàn toàn (chỉ RT-DETR cho mọi split, hậu xử lý v8, final 0.17762)
# Lấy thư mục src/; gặp lỗi thì dừng.
SRC="$(cd "$(dirname "$0")" && pwd)"; set -e
# DETECTOR=own: chỉ dùng detector tự train.
[ "${DETECTOR:-codetr}" = own ] && export PART=A
# Chạy lần lượt 4 stage.
bash "$SRC/stage0/stage0_prepare.sh"
bash "$SRC/stage1/stage1_detect.sh"
bash "$SRC/stage2/stage2_classify.sh"
bash "$SRC/stage3/stage3_postprocess.sh"
