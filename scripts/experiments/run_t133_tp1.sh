#!/bin/bash
# T133 bản chỉ T lớp (Tp = 1): kiểm tra Tp có phải thủ phạm làm final nllg tụt (0.17658). LightGBM 5 seed như exp_seeds. CPU ~15 phút.
#   nohup bash scripts/experiments/run_t133_tp1.sh > logs/t133_tp1.log 2>&1 &
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"
export PYTHONPATH="$SRC:$SRC/stage0:$SRC/stage1:$SRC/stage2:$SRC/stage3${PYTHONPATH:+:$PYTHONPATH}"
echo "== T chung, Tp = 1   $(date +%H:%M)"
python -u "$SRC/stage2/t133_fold_temp.py" --save ms_bgC --base MS_bgC --oof MS_bg_oofall --mode nllg --tp1 || exit 1
SAVE=ms_bgC BASE=MS_bgC_Tnllgp1 OOF=MS_bg_oofall_Tnllgp1 TAG=Tnllgp1 ENGINES=lgbm bash "$REPO/scripts/experiments/exp_seeds.sh"
echo "-- CV tuyệt đối từng seed (flat_allR):"
for s in 0 1 2 3 4; do awk -F, 'NR>1 && $1=="flat_allR"{print "   seed '$s' cv_map " $2}' "$RIVA3_OUT/t90_group_tree/results_lgbmTnllgp1_s$s.csv" 2>/dev/null; done
echo "=== DONE t133_tp1 $(date +%H:%M)"
