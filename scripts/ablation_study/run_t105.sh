#!/bin/bash
# T105: (A) mask SAM vs CellposeSAM theo lớp; (B) ứng viên lớp hiếm bác sĩ có thể bỏ sót + gallery. CPU, ~3–5 phút.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t105.sh > logs/t105.log 2>&1 &
echo "=== T105 $(date +%T)"
python -u src/ablation_study/t105_miss_check.py 2>&1 | grep -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
