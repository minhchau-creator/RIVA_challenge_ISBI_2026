#!/bin/bash
# v7 #7 ngữ cảnh ảnh leave-one-out (C) + #4 head cặp (NILM/INFL, LSIL/INFL, HSIL/SCC, ENDO/HSIL). Chỉ CPU, ~15 phút.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t90_pairs.sh > logs/t90pairs.log 2>&1 &
S=src
T51="python -u $S/t51_submit.py --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"
CFGS="flat_allR flat_allRC flat_allR_pair flat_allRC_pair"

echo "=== bước 1/3: t90 $CFGS $(date +%T)"
python -u $S/ablation_study/t90_group_tree.py --cfg $CFGS --suffix _cw0 --write 2>&1 | tr '\r' '\n' | grep -a --line-buffered -E "^==|^v5:|Error|LỖI"

echo "=== bước 2/3: t51 τ=1 $(date +%T)"
for c in $CFGS; do
  r=$($T51 --preds MS_bg_t90_${c}_cw0 --out t51_t90_${c}_cw0_tau1 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "$c tau 1: $r"
done

echo "=== bước 3/3: AP từng lớp $(date +%T)"
python -u $S/ablation_study/t92_class_ap.py t51_v5_tau1 $(for c in $CFGS; do echo -n "t51_t90_${c}_cw0_tau1 "; done) 2>&1 | grep -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
