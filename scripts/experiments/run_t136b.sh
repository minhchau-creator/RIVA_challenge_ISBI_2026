#!/bin/bash
# T136b chỉnh tâm mạnh hơn: ResNet18 pretrain ImageNet (crop 65) học trên GT train + FINE-TUNE trên độ lệch THẬT của top1 ở val (5 fold theo ảnh, OOF). CPU ~1–2 giờ.
#   nohup bash scripts/experiments/run_t136b.sh > logs/t136b.log 2>&1 &
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"
export PYTHONPATH="$SRC:$SRC/stage0:$SRC/stage1:$SRC/stage2:$SRC/stage3${PYTHONPATH:+:$PYTHONPATH}"
P=${PRED:-MS_bgT1_t90_flat_allR_lgbmT1_mean}; C="--topk 8 --box 100 --dedup 8 --merge_px 16 --la_tau 1 --alpha 1.25 --gamma 0.5"
echo "== [1] t136b ResNet18 chỉnh tâm (train GT) + fine-tune val   $(date +%H:%M)"
python -u "$SRC/stage3/t136_center_cnn.py" --pred $P ${P}_objg --arch r18 --crop 65 --epochs ${EPOCHS:-10} --bs 128 --lr 1e-3 --threads ${THREADS:-12} --tag r18 --ft_val $EXTRA 2>&1 || exit 1
t51() { echo "== t51 $1   $(date +%H:%M)"; shift; python -u "$SRC/stage3/t51_submit.py" "$@" 2>&1 | grep -a -E "mAP [0-9]|Error|Traceback" | sed -E 's/^.*: mAP/   mAP/'; }
echo "   (mốc objg .2465 | objg + cnn50 nhỏ .2499 | oracle tâm .3077)"
for v in r18 r1850 ft ft50; do t51 "objg + $v" --preds ${P}_objg_$v $C --out t51_t136b_objg_$v; done
echo "=== DONE t136b $(date +%H:%M)"
