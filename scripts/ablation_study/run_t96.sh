#!/bin/bash
# v7 #14: CONCH (ảnh + văn bản) làm bộ phát hiện thuộc tính -> nhóm K trong head cây v6. GPU ~20–40 phút (dump) + CPU ~20 phút.
# Cần: export CONCH_CKPT=~/ai4cytology/models/checkpoints/conch/pytorch_model.bin
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t96.sh > logs/t96.log 2>&1 &
S=src; T96="python -u $S/ablation_study/t96_conch_attr.py"
T51="python -u $S/t51_submit.py --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"

echo "=== bước 1/4: dump embedding ảnh CONCH (GPU), crop 224 + 448 $(date +%T)"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
$T96 dump 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a --line-buffered -E "CONCH|dump|->|Error|Traceback" || { echo "=== LỖI bước 1"; exit 1; }
[ -f "$RIVA3_WORK/t76/ms_bg/t96_img448.npy" ] || { echo "=== LỖI: không có t96_img448.npy"; exit 1; }

echo "=== bước 2/4: điểm thuộc tính + CỔNG đúng chiều y văn + probe UNI2-h $(date +%T)"
$T96 attr 2>&1 | grep -a -v -i -E "warn|pytree"

echo "=== bước 3/4: t90 flat_allR / + K (thuộc tính CONCH) / + Ki (đối chứng: embedding ảnh CONCH) + t51 $(date +%T)"
python -u $S/ablation_study/t90_group_tree.py --cfg flat_allR flat_allRK flat_allRKi --suffix _cw0 --write 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a -E "^==|^v5:|nhóm K|Error|LỖI"
for c in flat_allR flat_allRK flat_allRKi; do
  r=$($T51 --preds MS_bg_t90_${c}_cw0 --out t51_t90_${c}_cw0_tau1 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "$c tau 1: $r"
done

echo "=== bước 4/4: AP từng lớp $(date +%T)"
python -u $S/ablation_study/t92_class_ap.py t51_v5_tau1 t51_t90_flat_allR_cw0_tau1 t51_t90_flat_allRK_cw0_tau1 t51_t90_flat_allRKi_cw0_tau1 2>&1 | grep -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
