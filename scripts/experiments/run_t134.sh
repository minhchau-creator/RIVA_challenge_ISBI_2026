#!/bin/bash
# T134 chấm lại điểm detection kiểu tier66 (Center-DETR, đội Yan Kong) trên VAL SẠCH của detector top1 + oracle định vị. CHỈ CPU (~10–20 phút).
#   nohup bash scripts/experiments/run_t134.sh > logs/t134.log 2>&1 &
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"
export PYTHONPATH="$SRC:$SRC/stage0:$SRC/stage1:$SRC/stage2:$SRC/stage3${PYTHONPATH:+:$PYTHONPATH}"
P=${PRED:-MS_bgT1_t90_flat_allR_lgbmT1_mean}; C="--topk 8 --box 100 --dedup 8 --merge_px 16 --la_tau 1"
echo "== [1] t134 học điểm objectness trên val (5 fold theo ảnh)   $(date +%H:%M)"
python -u "$SRC/stage3/t134_objectness.py" --pred $P --tier66 --oracle 2>&1 | grep -a -v "tier66 [0-9]*[1-9] ảnh" || exit 1
t51() { echo "== t51 $1   $(date +%H:%M)"; shift; python -u "$SRC/stage3/t51_submit.py" "$@" 2>&1 | grep -a -E "mAP [0-9]|Error|Traceback" | sed -E 's/ S=100.0 w=0.0//; s/ lora_w=0.0//; s/ bias=0.0 calib=none plab2_w=0.0 γ_SCC=-1.0//'; }
t51 "MỐC (det gốc)" --preds $P $C --alpha 1.25 --gamma 1 --out t51_t134_goc
t51 "ORACLE tâm (trần định vị)" --preds ${P}_orxy $C --alpha 1.25 --gamma 1 --out t51_t134_orxy
t51 "obj (det := s)" --preds ${P}_obj $C --alpha 0.5 1 1.5 2 --gamma 0 0.5 1 --out t51_t134_obj
t51 "objg (det := √(det·s))" --preds ${P}_objg $C --alpha 1 1.25 1.5 2 --gamma 0.5 1 --out t51_t134_objg
echo "=== DONE t134 $(date +%H:%M)"
