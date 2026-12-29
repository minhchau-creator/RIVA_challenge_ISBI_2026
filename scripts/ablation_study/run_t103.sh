#!/bin/bash
# T103: bác sĩ chọn tế bào nào để gán nhãn? Chỉ CPU, ~10–20 phút. Chạy từ gốc repo:
#   nohup bash scripts/ablation_study/run_t103.sh > logs/t103.log 2>&1 &
S=src
echo "=== T103 phân tích thói quen gán nhãn $(date +%T)"
python -u $S/ablation_study/t103_label_policy.py 2>&1 | grep -a --line-buffered -v -i -E "warn|pytree|ConvergenceWarning"
echo "=== DONE $(date +%T)"
