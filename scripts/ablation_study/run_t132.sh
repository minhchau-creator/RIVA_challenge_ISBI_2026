#!/bin/bash
# T132 xếp hạng theo thói quen gán nhãn (PU-SAR propensity) trên nền LightGBM 5 seed (ms_bgC). CPU, ~25–35 phút.
#   nohup bash scripts/ablation_study/run_t132.sh > logs/t132.log 2>&1 &
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"
export PYTHONPATH="$SRC:$SRC/stages:$SRC/codetr:$SRC/ablation_study${PYTHONPATH:+:$PYTHONPATH}"
SAVE=ms_bgC; BASE=MS_bgC; OOF=MS_bg_oofall; V6=${BASE}_t90_flat_allR_lgbm_mean
T51="--topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"
python -c "import lightgbm" 2>/dev/null || pip install -q lightgbm
for s in 0 1 2 3 4; do
  if [ -f "$RIVA3_WORK/stage4/oof_t90_flat_allR_prop_s$s.csv" ]; then echo "== [1] OOF v6 seed $s: đã có"; continue; fi
  echo "== [1] OOF v6 LightGBM seed $s   $(date +%H:%M)"
  python -u "$SRC/ablation_study/t90_group_tree.py" --save $SAVE --oof $OOF --base $BASE --base_fold "${BASE}_f{f}" --cfg flat_allR --engine lgbm --seed_i $s --bag 0.9 --save_oof --suffix _prop_s$s 2>&1 \
    | grep --line-buffered -a -E "^== flat_allR|Error|Traceback"
done
echo "== [2] propensity CV + ghi pred   $(date +%H:%M)"
python -u "$SRC/ablation_study/t132_propensity.py" --save $SAVE --oof $OOF --v6 $V6 || { echo "!! t132 lỗi"; exit 1; }
echo "== [3] t51 val: mốc + từng biến thể   $(date +%H:%M)"
for v in "" _prop_w0.25 _prop_w0.5 _prop_w0.75 _prop_w1 _bud_b0.25 _bud_b0.5 _bud_b1; do
  printf "%-14s" "${v:-mốc}"
  python -u "$SRC/t51_submit.py" --preds ${V6}$v $T51 --out t132${v:-_base} 2>&1 | grep -a -E "mAP [0-9]|Error" | sed 's/^.*: mAP/ val mAP/' | head -1
done
echo "file nộp: $RIVA3_OUT/t132<biến thể>/results_final.csv"
echo "=== DONE t132 $(date +%H:%M)"
