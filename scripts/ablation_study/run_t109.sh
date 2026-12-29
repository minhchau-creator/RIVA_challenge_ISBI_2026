#!/bin/bash
# E1: probe đóng băng UNI2-h vs UniCAS vs CervixFM trên ~16k tế bào GT (train + val), CV 5 fold theo slide. GPU ~30–45 phút + CPU ~10 phút.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t109.sh > logs/t109.log 2>&1 &
S=src/ablation_study
echo "=== bước 1/2: dump embedding $(date +%T)"
python -u $S/t109_fm_probe.py dump --enc uni2 unicas cervixfm 2>&1 | grep -a --line-buffered -E "^\[t109\]|^\[unicas\]|^\[cervixfm\]|Error|Traceback|assert"
echo "=== bước 2/2: probe hồi quy logistic CV theo slide $(date +%T)"
python -u $S/t109_fm_probe.py eval 2>&1 | grep -v -i -E "warn|converge"
echo "=== DONE $(date +%T)"
