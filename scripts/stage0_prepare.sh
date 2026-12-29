#!/bin/bash
# STAGE 0 · Chuẩn bị: mask nhân CellposeSAM (mọi ảnh) -> bảng nhân nuclei.csv -> độ lệch nhãn (label_bias.json).
# Mặc định TẢI mask đã dùng cho bài nộp 0.18623 (CellposeSAM fine-tune, 16 MB, 1109 ảnh) từ Google Drive -> vài phút.
# Ảnh nào vẫn thiếu mask (hoặc NO_MASK_DOWNLOAD=1) -> tự tạo bằng Cellpose-SAM công khai (GPU ~1–2 giờ, kết quả có thể lệch nhẹ).
# fold_assignment.py (chia 5 fold ảnh train theo slide) là thư viện, không chạy ở đây: stage 1 (attach_labels_to_points) và stage 2 (training_samples) import nó.
# Chạy từ gốc repo:  nohup bash scripts/stage0_prepare.sh > logs/stage0.log 2>&1 &
# Nạp đường dẫn và môi trường.
source "$(dirname "$0")/_common.sh"; set -e
# KHỐI 1. Thiếu mask thì tải bộ mask đã làm sẵn từ Google Drive.
MASK_GDRIVE_ID=${MASK_GDRIVE_ID:-1sv47GlKRMM0b0dK0JFRs9leSCngT6MRg}   # https://drive.google.com/file/d/1sv47GlKRMM0b0dK0JFRs9leSCngT6MRg
N=$(find "$RIVA_MASK_DIR" -name "*.npz" 2>/dev/null | wc -l)
if [ "$N" -lt 1109 ] && [ -z "$NO_MASK_DOWNLOAD" ]; then
  step "0.0 tải mask CellposeSAM (bản dùng cho bài nộp) từ Google Drive -> $RIVA_MASK_DIR"
  TMP=$(mktemp -d); mkdir -p "$RIVA_MASK_DIR"
  curl -sL -o "$TMP/RIVA_mask.zip" "https://drive.usercontent.google.com/download?id=$MASK_GDRIVE_ID&export=download&confirm=t"
  unzip -q "$TMP/RIVA_mask.zip" -d "$TMP" && cp -r "$TMP/RIVA_mask/." "$RIVA_MASK_DIR/" && rm -rf "$TMP"
  echo "   có $(find "$RIVA_MASK_DIR" -name '*.npz' | wc -l) mask"
fi
# KHỐI 2. Ảnh nào vẫn thiếu thì tự tạo mask.
step "0.1 mask nhân cho ảnh còn thiếu (Cellpose-SAM công khai) -> $RIVA_MASK_DIR"
python -u "$SRC/stage0/cellpose_masks.py" --splits train val test final
# KHỐI 3. Lập bảng số đo của từng nhân.
step "0.2 bảng nhân -> nuclei.csv, nuclei_area_range.json"
[ -f "$W/nuclei.csv" ] || python -u "$SRC/stage0/nuclei_table.py"
# KHỐI 4. Đo độ lệch nhãn. Đã có file kết quả thì bỏ qua.
step "0.3 độ lệch toạ độ nhãn so với tâm nhân -> label_bias.json"
[ -f "$W/label_bias.json" ] || python -u "$SRC/stage0/estimate_label_bias.py"
step "DONE STAGE 0"
