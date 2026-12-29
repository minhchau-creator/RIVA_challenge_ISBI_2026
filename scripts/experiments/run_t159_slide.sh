#!/bin/bash
# T159 kiểm tra RÒ SLIDE: chạy lại full / oponly / noctx với fold theo SLIDE (val = 131 patch nhưng chỉ 11 slide).
#   Nếu lợi OOF +.032 (fold theo ảnh) tụt về ~0 -> lợi cũ là do patch cùng slide nằm ở cả phần học lẫn phần đo.
#   nohup bash scripts/experiments/run_t159_slide.sh > logs/t159_slide.log 2>&1 &
source "$(dirname "$0")/../_common.sh"; set -o pipefail
mkdir -p "$REPO/logs/t159"
declare -A CFG=([full_sl]="" [oponly_sl]="--no_z --no_m --no_ctx" [noctx_sl]="--no_ctx")
step "[1] full_sl oponly_sl noctx_sl song song (fold theo slide)"
for N in full_sl oponly_sl noctx_sl; do
  ( python -u "$SRC/stage2/t159_codetr_refine.py" --tag $N --group slide ${CFG[$N]} > "$REPO/logs/t159/$N.log" 2>&1; echo "   xong [$N] $(date +%T)" ) &
done
wait
for N in full_sl oponly_sl noctx_sl; do
  echo "--- $N"; grep -a -E "fold theo slide|^== seed|keep:|row :" "$REPO/logs/t159/$N.log" | sed 's/^/   /' || { echo "   !! lỗi:"; tail -15 "$REPO/logs/t159/$N.log"; }
done
echo "--- so: fold theo ẢNH (cũ) full keep .2764 | oponly .2573 | noctx .2654 | mốc D_keep .2447"
step "DONE t159_slide"
