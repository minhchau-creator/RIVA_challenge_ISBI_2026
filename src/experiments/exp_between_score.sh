#!/bin/bash
# Điểm "lưng chừng" ASCUS/ASCH: đo AP mức nút (an_between_score.py) rồi chạy t51 (tham số 0.18623) cho gốc + 3 biến thể -> val mAP + file nộp final.
# Chạy từ thư mục repo, sau khi source môi trường:  bash src/experiments/exp_between_score.sh 2>&1 | tee logs/between_score.log
set -o pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"; V6=MS_bgC_t90_flat_allR_cw0
python -u "$SRC/experiments/an_between_score.py" || exit 1
for v in "" _btw_geo0p5 _btw_add0p5 _btw_ud0p25; do
  echo "== t51 ${V6}${v:-  (gốc 0.18623)}"
  python -u "$SRC/stage3/t51_submit.py" --preds ${V6}${v} --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out btw${v:-_base} 2>&1 | grep -a -E "mAP [0-9]|final|^->"
done
echo "=== DONE"
