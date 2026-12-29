#!/bin/bash
# T135 dời tâm detection (phần "mean offset" của post-processing Center-DETR, đội Yan Kong), bản CPU học trên val sạch của top1. ~10 phút.
#   nohup bash scripts/experiments/run_t135.sh > logs/t135.log 2>&1 &
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"
export PYTHONPATH="$SRC:$SRC/stage0:$SRC/stage1:$SRC/stage2:$SRC/stage3${PYTHONPATH:+:$PYTHONPATH}"
P=${PRED:-MS_bgT1_t90_flat_allR_lgbmT1_mean}; C="--topk 8 --box 100 --dedup 8 --merge_px 16 --la_tau 1 --alpha 1.25 --gamma 1"
echo "== [1] t135 học độ dời tâm trên val (5 fold theo ảnh)   $(date +%H:%M)"
python -u "$SRC/stage3/t135_offset.py" --pred $P 2>&1 | grep -a -v "ảnh: [0-9]*[1-9] ảnh" || exit 1
t51() { echo "== t51 $1   $(date +%H:%M)"; shift; python -u "$SRC/stage3/t51_submit.py" "$@" 2>&1 | grep -a -E "mAP [0-9]|Error|Traceback" | sed -E 's/^.*: mAP/   mAP/'; }
t51 "MỐC .2378 / ORACLE .3077 — dời hằng số (offc)" --preds ${P}_offc $C --out t51_t135_offc
t51 "dời học được (off)" --preds ${P}_off $C --out t51_t135_off
t51 "một nửa độ dời (off50)" --preds ${P}_off50 $C --out t51_t135_off50
echo "=== DONE t135 $(date +%H:%M)"
