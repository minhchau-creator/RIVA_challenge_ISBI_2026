#!/bin/bash
# T136 CNN nhỏ chỉnh tâm (học trên GT train, CPU ~15–30 phút) -> áp lên nút top1 (gốc + objg của T134) -> t51 val.
#   nohup bash scripts/experiments/run_t136.sh > logs/t136.log 2>&1 &
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"
export PYTHONPATH="$SRC:$SRC/stage0:$SRC/stage1:$SRC/stage2:$SRC/stage3${PYTHONPATH:+:$PYTHONPATH}"
P=${PRED:-MS_bgT1_t90_flat_allR_lgbmT1_mean}; C="--topk 8 --box 100 --dedup 8 --merge_px 16 --la_tau 1"
echo "== [1] t136 học CNN chỉnh tâm trên GT train + dời nút top1   $(date +%H:%M)"
python -u "$SRC/stage3/t136_center_cnn.py" --pred $P ${P}_objg $EXTRA 2>&1 || exit 1
t51() { echo "== t51 $1   $(date +%H:%M)"; shift; python -u "$SRC/stage3/t51_submit.py" "$@" 2>&1 | grep -a -E "mAP [0-9]|Error|Traceback" | sed -E 's/^.*: mAP/   mAP/'; }
echo "   (mốc: gốc .2378 | objg .2465 | oracle tâm .3077)"
t51 "gốc + cnn" --preds ${P}_cnn $C --alpha 1.25 --gamma 1 --out t51_t136_cnn
t51 "gốc + cnn50" --preds ${P}_cnn50 $C --alpha 1.25 --gamma 1 --out t51_t136_cnn50
t51 "objg + cnn" --preds ${P}_objg_cnn $C --alpha 1.25 --gamma 0.5 --out t51_t136_objg_cnn
t51 "objg + cnn50" --preds ${P}_objg_cnn50 $C --alpha 1.25 --gamma 0.5 --out t51_t136_objg_cnn50
echo "=== DONE t136 $(date +%H:%M)"
