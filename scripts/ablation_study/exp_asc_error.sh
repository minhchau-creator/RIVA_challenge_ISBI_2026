#!/bin/bash
# Phân tích lỗi ASCUS / ASCH (CPU ~3 phút; cần oof_t90_flat_allR_an.csv từ exp_tree_explain.sh). Chạy từ gốc repo.
source "$(dirname "$0")/../_common.sh"; set -e
[ -f "$RIVA3_WORK/stage4/oof_t90_flat_allR_an.csv" ] || { echo "thiếu OOF -> chạy exp_tree_explain.sh trước"; exit 1; }
[ -f "$RIVA3_OUT/best_v6/results_final.csv" ] || bash "$REPO/scripts/stage3_postprocess.sh" 2>&1 | grep --line-buffered -a "mAP\|DONE"
python -u "$SRC/ablation_study/an_asc_error.py" 2>&1 | grep --line-buffered -a -v -i warn
