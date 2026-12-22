#!/bin/bash
# STAGE 1 · TẦNG 1: ĐỊNH VỊ NHÂN (chưa phân lớp).
#   1A. RT-DETR-X + P2 tự train  -> nodes.csv        (nút của ẢNH TRAIN, để học tầng 2)
#   1B. Co-DETR top-1 (đóng băng) -> nodes_top1.csv   (nút của ảnh val / test / final, kèm điểm det và điểm lớp s_c)
# Co-DETR không chạy trên ảnh train vì nó đã được train trên chính các ảnh đó: điểm det trên train sẽ quá tự tin.
# Chạy từ gốc repo:  nohup bash src/stage1/stage1_detect.sh > logs/stage1.log 2>&1 &
#   Bỏ hiệu chỉnh tâm của 1A: --no_refine · Co-DETR trên CPU: CODETR_DEVICE=cpu
source "$(dirname "$0")/../_common.sh"; set -e
step "1A RT-DETR (ảnh train) -> nodes.csv"
python -u "$SRC/stage1/stage1_detect.py" --part A "$@"
step "1B Co-DETR top-1 (val / test / final) -> nodes_top1.csv"
bash "$SRC/experiments/run_top1_det.sh"
step "DONE STAGE 1"
