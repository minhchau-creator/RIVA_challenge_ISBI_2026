#!/bin/bash
# T111: phân tích lỗi sâu cho v6 (oracle tách rác có nhân / không nhân, AP từng lớp theo nguồn lỗi, TIDE top-N, lệch val vs final). CPU, ~10–15 phút.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t111.sh > logs/t111.log 2>&1 &
echo "=== T111 $(date +%T)"
python -u src/ablation_study/t111_deep_errors.py --preds MS_bg_t90_flat_allR_cw0 2>&1 | grep -a -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
