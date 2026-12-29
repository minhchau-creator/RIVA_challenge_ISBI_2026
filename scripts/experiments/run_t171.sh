#!/bin/bash
# T171: suy luận từ ảnh + đo thời gian. MODEL=both (mặc định) | t167 | v5.  SMOKE=1: thử 2 ảnh.
#   source ~/riva/activate.sh && cd ~/riva/code && MODEL=both bash scripts/experiments/run_t171.sh
source "$(dirname "$0")/../_common.sh"; set -o pipefail
# Cấu hình và chế độ chạy thử.
MODEL=${MODEL:-both}; L=""; D="$RIVA3_OUT/t171_infer_time"
[ "${SMOKE:-0}" = 1 ] && { L="--limit 2"; D="${D}_smoke"; }
PY="python -u $SRC/experiments/t171_infer_time.py"
# BƯỚC 1. Kiểm tra đủ file trước khi chạy.
step "[1] kiểm tra file / gói"; $PY check $L || exit 1
# BƯỚC 2, 3. Chạy Co-DETR (env riêng) rồi phần còn lại của T167.
if [ "$MODEL" != v5 ]; then
  REL=projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco_instance_isbi_a_final.py; CH=""
  for h in "${CODETR_HOME:-}" "$HOME/riva/codetr" "$HOME/riva/codetr_home"; do [ -n "$h" ] && [ -f "$h/Co-DETR/$REL" ] && { CH="$h"; break; }; done
  CK=${TOP1_CKPT:-$HOME/riva/top1/RIVA_Track_A_codetr_instance.pth}
  [ -n "$CH" ] && [ -f "$CK" ] || { echo "LỖI: không thấy Co-DETR ($REL) hoặc checkpoint $CK"; exit 1; }
  step "[2] Co-DETR (env ${CODETR_CONDA_ENV:-codetr}, $CH)"; $PY list $L || exit 1
  ( conda activate "${CODETR_CONDA_ENV:-codetr}" && cd "$CH/Co-DETR" && PYTHONPATH="$CH/Co-DETR" python -u "$SRC/experiments/t171_codetr_time.py" --config "$REL" --ckpt "$CK" \
      --list "$D/imgs.txt" --out_csv "$D/codetr_raw.csv" --out_json "$D/codetr_time.json" 2>&1 | grep --line-buffered -a -v -i "warn" ) || exit 1
  step "[3] bản tốt nhất T167: phần sau Co-DETR"; $PY t167 $L || exit 1
fi
# BƯỚC 4. Chạy bản v5 cũ để so.
if [ "$MODEL" != t167 ]; then step "[4] v5 (RT-DETR)"; $PY v5 $L || exit 1; fi
# BƯỚC 5. Lập báo cáo thời gian.
step "[5] báo cáo"; $PY report $L
echo "=== DONE run_t171 $(date +%T)"
