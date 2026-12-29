#!/bin/bash
# Hiệu chỉnh xác suất (temp / vector / Dirichlet / Dirichlet + nhãn mềm theo thang Bethesda) thay hoặc chồng lên head cây HGB.
# Cần stage4/oof_t90_flat_allR_an.csv (t90 --save_oof). Chạy từ repo sau khi conda activate + source môi trường:
#   bash scripts/experiments/exp_dircal.sh 2>&1 | tee logs/dircal.log
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"
export PYTHONPATH="$SRC:$SRC/stage0:$SRC/stage1:$SRC/stage2:$SRC/stage3${PYTHONPATH:+:$PYTHONPATH}"
python -u "$SRC/experiments/an_dircal.py" || exit 1
for p in MS_bgC MS_bgC_cal_dir MS_bgC_cal_dir_ord MS_bgC_t90_flat_allR_cw0 MS_bgC_t90_flat_allR_cw0_cal_vector MS_bgC_t90_flat_allR_cw0_cal_dir MS_bgC_t90_flat_allR_cw0_cal_dir_ord; do
  echo "== t51 $p"
  python -u "$SRC/stage3/t51_submit.py" --preds $p --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out cal_$p 2>&1 | grep -a -E "mAP [0-9]|^->|Error"
done
echo "=== DONE"
