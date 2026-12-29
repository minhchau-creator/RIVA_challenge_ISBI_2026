#!/bin/bash
# t95 PROMPT v2 (chỉ cái nhìn thấy: nhân, N:C, màu nhuộm Pap, so với tế bào xung quanh, sắp xếp) + mỏ neo CỐ ĐỊNH vs HỌC ĐƯỢC. CONCH text. Chỉ CPU, ~30 phút.
# Cần: export CONCH_CKPT=~/ai4cytology/models/checkpoints/conch/pytorch_model.bin
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t95_v2.sh > logs/t95_v2.log 2>&1 &
S=src; ENC=${ENC:-conch}; LAM=${LAM:-0.01}
T95="python -u $S/ablation_study/t95_text_anchor.py"
T51="python -u $S/t51_submit.py --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"

echo "=== bước 1/5: CỔNG — mô tả v2 -> $ENC, so tách lớp với v1 $(date +%T)"
for p in v1 v2; do echo "--- prompt $p"; $T95 sim --enc $ENC --prompt $p 2>&1 | grep -a -v -i -E "warn|pytree"; done
[ -f outputs/pipeline_3/t95_text_anchor/text_${ENC}_v2.npy ] || { echo "=== LỖI: không mã hoá được prompt v2"; exit 1; }

echo "=== bước 2/5: head v2, mỏ neo CỐ ĐỊNH vs control $(date +%T)"
$T95 head --enc $ENC --prompt v2 2>&1 | grep -a -v -i -E "warn|pytree"
echo "=== bước 3/5: head v2, mỏ neo HỌC ĐƯỢC (phạt L2 = $LAM) vs control $(date +%T)"
$T95 head --enc $ENC --prompt v2 --learn_anchor $LAM 2>&1 | grep -a -v -i -E "warn|pytree"

echo "=== bước 4/5: t90 + t51 τ=1 cho từng bản $(date +%T)"
for tag in ${ENC}_v2 ${ENC}_v2_learn; do
  python -u $S/ablation_study/t90_group_tree.py --cfg flat_allRT flat_allRTc --text_enc $tag --suffix _cw0_$tag --write 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a -E "^== |nhóm T|Error|LỖI" | sed "s/^/[$tag] /"
  for c in flat_allRT flat_allRTc; do
    r=$($T51 --preds MS_bg_t90_${c}_cw0_$tag --out t51_t90_${c}_cw0_${tag}_tau1 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "[$tag] $c tau 1: $r"
  done
done

echo "=== bước 5/5: AP từng lớp (mốc v5, v6) $(date +%T)"
python -u $S/ablation_study/t92_class_ap.py t51_v5_tau1 t51_t90_flat_allR_cw0_tau1 t51_t90_flat_allRT_cw0_${ENC}_v2_tau1 t51_t90_flat_allRT_cw0_${ENC}_v2_learn_tau1 t51_t90_flat_allRTc_cw0_${ENC}_v2_tau1 2>&1 | grep -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
