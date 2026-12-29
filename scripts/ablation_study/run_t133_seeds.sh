#!/bin/bash
# T133 bước 2: nền gốc ms_bgC + hiệu chỉnh nhiệt độ (nllg = T chung, nll = T theo fold), LightGBM 5 seed như exp_seeds (mốc: CV gain +.0133, CV tuyệt đối .2354, val t51 mean .2630).
#   nohup bash scripts/ablation_study/run_t133_seeds.sh > logs/t133_seeds.log 2>&1 &
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"
export PYTHONPATH="$SRC:$SRC/stages:$SRC/codetr:$SRC/ablation_study${PYTHONPATH:+:$PYTHONPATH}"
echo "== [nllg] T chung   $(date +%H:%M)"
python -u "$SRC/ablation_study/t133_fold_temp.py" --save ms_bgC --base MS_bgC --oof MS_bg_oofall --mode nllg || exit 1
for m in nllg nll; do
  echo "##### 5 seed LightGBM, T$m   $(date +%H:%M)"
  SAVE=ms_bgC BASE=MS_bgC_T$m OOF=MS_bg_oofall_T$m TAG=T$m ENGINES=lgbm bash "$REPO/scripts/ablation_study/exp_seeds.sh"
  echo "-- CV tuyệt đối từng seed (flat_allR), T$m:"
  for s in 0 1 2 3 4; do awk -F, 'NR>1 && $1=="flat_allR"{print "   seed '$s' cv_map " $2}' "$RIVA3_OUT/t90_group_tree/results_lgbmT${m}_s$s.csv" 2>/dev/null; done
done
echo "=== DONE t133_seeds $(date +%H:%M)"
