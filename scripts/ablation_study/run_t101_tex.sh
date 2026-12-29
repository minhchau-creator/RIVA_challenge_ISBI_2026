#!/bin/bash
# v7 #21: nhóm F (độ hạt chromatin, lồi lõm viền nhân, độ thuôn; có bản so với ảnh) nhắm NILM ↔ INFL ↔ LSIL (52 % lỗi). Chỉ CPU, ~10 phút.
# Hai bản: F cho mọi lớp (flat_allRF) và F CHỈ cho NILM / INFL / LSIL theo thiết kế (--mix_force), các lớp khác giữ v6.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t101_tex.sh > logs/t101.log 2>&1 &
S=src
T51="python -u $S/t51_submit.py --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"

echo "=== bước 1/3: tính nhóm F + t90 flat_allR / flat_allRF + ép F cho NILM INFL LSIL $(date +%T)"
python -u $S/ablation_study/t90_group_tree.py --cfg flat_allR flat_allRF --mix --mix_base flat_allR --mix_force NILM INFL LSIL --suffix _cw0_F --write 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a --line-buffered -E "^==|^v5:|nhóm F|chromatin|^ÉP|^CHỌN|^nguon|^lop|^[A-Z]{4,5} |Error|Traceback"
echo "=== bước 2/3: t51 τ=1 $(date +%T)"
for p in flat_allRF_cw0_F mix_NILM_INFL_LSIL_cw0_F; do
  r=$($T51 --preds MS_bg_t90_$p --out t51_$p 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "$p τ=1: $r"
done
echo "=== bước 3/3: AP từng lớp + confusion τ=0 $(date +%T)"
python -u $S/ablation_study/t92_class_ap.py t51_t90_flat_allR_cw0_tau1 t51_flat_allRF_cw0_F t51_mix_NILM_INFL_LSIL_cw0_F 2>&1 | grep -v -i -E "warn|pytree"
python -u $S/ablation_study/t91_confusion_compare.py --a MS_bg_t90_flat_allR_cw0 --b MS_bg_t90_mix_NILM_INFL_LSIL_cw0_F --tau 0 2>&1 | grep -a -A 12 -E "Tỉ lệ dự đoán đúng|Confusion MS_bg_t90_mix" | grep -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
