#!/bin/bash
# STAGE 0 · Chuẩn bị: mask nhân CellposeSAM (mọi ảnh) -> bảng nhân nuclei.csv -> độ lệch nhãn (label_bias.json). GPU ~1–2 giờ (Cellpose), CPU ~10 phút.
# Chạy từ gốc repo:  nohup bash src/stage0/stage0_prepare.sh > logs/stage0.log 2>&1 &
source "$(dirname "$0")/../_common.sh"; set -e
step "0.1 mask nhân CellposeSAM -> $RIVA_MASK_DIR"
python -u "$SRC/stage0/cellpose_masks.py" --splits train val test final
step "0.2 bảng nhân (t10) -> nuclei.csv, nuclei_area_range.json"
[ -f "$W/nuclei.csv" ] || python -u "$SRC/stage0/t10_nuclei.py"
step "0.3 độ lệch toạ độ nhãn so với tâm nhân (t11) -> label_bias.json"
[ -f "$W/label_bias.json" ] || python -u "$SRC/stage0/t11_label_bias.py"
step "DONE STAGE 0"
