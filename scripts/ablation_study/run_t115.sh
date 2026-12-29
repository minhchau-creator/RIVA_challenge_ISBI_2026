#!/bin/bash
# T115: báo cáo chi tiết recall RT-DETR (qua từng bước pipeline) + phân loại v5 vs v6 (lớp / cặp / tầng cây / slide). CPU, ~5 phút.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t115.sh > logs/t115.log 2>&1 &
echo "=== T115 $(date +%T)"
python -u src/ablation_study/t115_report.py 2>&1 | grep -a -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
