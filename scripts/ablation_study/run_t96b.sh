#!/bin/bash
# v7 #14b: thuộc tính CONCH CHUẨN HOÁ THEO ẢNH (Kr = K − mặt bằng ảnh, như R). Dùng lại t96_attr.npy đã có, chỉ CPU, ~15 phút.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t96b.sh > logs/t96b.log 2>&1 &
S=src; CFGS="flat_allRK flat_allRKr flat_allRKKr"
T51="python -u $S/t51_submit.py --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"

echo "=== bước 1/3: t90 $CFGS $(date +%T)"
python -u $S/ablation_study/t90_group_tree.py --cfg $CFGS --suffix _cw0 --write 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a --line-buffered -E "^==|^v5:|nhóm K|Error|LỖI"
echo "=== bước 2/3: t51 τ=1 $(date +%T)"
for c in $CFGS; do
  r=$($T51 --preds MS_bg_t90_${c}_cw0 --out t51_t90_${c}_cw0_tau1 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "$c tau 1: $r"
done
echo "=== bước 3/3: AP từng lớp $(date +%T)"
python -u $S/ablation_study/t92_class_ap.py t51_v5_tau1 t51_t90_flat_allR_cw0_tau1 $(for c in $CFGS; do echo -n "t51_t90_${c}_cw0_tau1 "; done) 2>&1 | grep -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
