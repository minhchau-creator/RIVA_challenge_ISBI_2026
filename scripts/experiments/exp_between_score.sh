#!/bin/bash
# Điểm "lưng chừng" ASCUS/ASCH: đo AP mức nút (an_between_score.py) rồi chạy t51 (tham số 0.18623) cho gốc + 5 biến thể -> val mAP + file nộp final.
# Chạy từ thư mục repo, sau khi conda activate + source môi trường:  bash scripts/experiments/exp_between_score.sh 2>&1 | tee logs/between_score.log
# SKIP_SCORE=1: bỏ bước đo, chỉ chạy t51 (pred đã ghi).
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"; V6=MS_bgC_t90_flat_allR_cw0
export PYTHONPATH="$SRC:$SRC/stage0:$SRC/stage1:$SRC/stage2:$SRC/stage3${PYTHONPATH:+:$PYTHONPATH}"
if [ "${SKIP_SCORE:-0}" != 1 ]; then python -u "$SRC/experiments/an_between_score.py" || exit 1; fi
for v in "" _btw_geo0p5_ASCH _btw_ud0p5_ASCH _btw_geo0p5 _btw_add0p5 _btw_ud0p25; do
  echo "== t51 ${V6}${v:-  (gốc 0.18623)}"
  python -u "$SRC/stage3/t51_submit.py" --preds ${V6}${v} --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out btw${v:-_base} 2>&1 | grep -a -E "mAP [0-9]|final|^->|Error"
done
echo "=== DONE"
