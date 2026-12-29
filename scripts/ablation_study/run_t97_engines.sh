#!/bin/bash
# So sánh THUẬT TOÁN cho head v6 (cùng đặc trưng flat_allR, cùng OOF / CV / val): HGB (v6) · LightGBM · XGBoost · RandomForest · ExtraTrees · Logistic · MLP
# + lưới siêu tham số HGB. Chỉ CPU. Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t97_engines.sh > logs/t97.log 2>&1 &
S=src; T90="python -u $S/ablation_study/t90_group_tree.py --cfg flat_allR --write"
T51="python -u $S/t51_submit.py --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"
RUNS=()

run() {   # $1 = tên, các tham số còn lại cho t90
  n=$1; shift; echo "=== $n $(date +%T)"
  $T90 --suffix _e_$n "$@" 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a -E "^== flat|Error|Traceback|No module" | sed "s/^/[$n] /"
  r=$($T51 --preds MS_bg_t90_flat_allR_e_$n --out t51_t97_$n 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "[$n] t51 τ=1: $r"; RUNS+=("$n: $r")
}

echo "=== thư viện có sẵn:"; for m in xgboost lightgbm; do python -c "import $m" 2>/dev/null && echo "  $m: có" || echo "  $m: KHÔNG (bỏ qua)"; done
run hgb_d3_v6   --engine hgb --depth 3 --iters 300 --lr 0.05 --leaf 40
python -c "import lightgbm" 2>/dev/null && run lgbm   --engine lgbm --depth 4 --iters 400 --lr 0.05 --leaf 40
python -c "import xgboost" 2>/dev/null && run xgb     --engine xgb --depth 4 --iters 400 --lr 0.05 --leaf 40
run rf          --engine rf --leaf 40
run et          --engine et --leaf 40
run lr          --engine lr
run mlp         --engine mlp
run hgb_d4      --engine hgb --depth 4 --iters 400 --lr 0.05 --leaf 40
run hgb_d6      --engine hgb --depth 6 --iters 600 --lr 0.03 --leaf 80
run hgb_d2      --engine hgb --depth 2 --iters 600 --lr 0.05 --leaf 40

echo; echo "=== TÓM TẮT t51 τ=1 (v6 = .2203; cổng .2253)"; for x in "${RUNS[@]}"; do echo "  $x"; done
echo "=== DONE $(date +%T)"
