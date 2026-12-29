#!/bin/bash
# R1b: giới hạn tanh kiểu HieraNuc THEO LỚP, chọn bằng CV (không dùng val để chọn). CPU, ~15–20 phút.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t107.sh > logs/t107.log 2>&1 &
# (A) CV chọn: gốc = c=1 cho mọi lớp; lớp nào CV tăng >= .005 (dương >= 4/5 fold) khi dùng c=2 / 3 / không giới hạn thì đổi  -> bản sạch
# (B) thiết kế lấy từ R1a (nhìn val): c=1 cho mọi lớp, HSIL + ASCH không giới hạn -> lạc quan, chỉ tham khảo
# Mốc: v6 t51 τ=1 .2203 | cổng .2253
S=src; P=MS_bg_t90
T51="python -u $S/t51_submit.py --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"
F="^==|^v5:|CHỌN|ÉP|AP từng lớp trên CV|^[A-Z]{3,5} |Error|Traceback"

echo "=== bước 1/3: t90 + giới hạn + chọn c theo lớp bằng CV $(date +%T)"
python -u $S/ablation_study/t90_group_tree.py --cfg flat_allR --bounds 0.5 1 2 3 --mix --mix_base flat_allR_b1 --suffix _r1b --write 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a --line-buffered -E "$F"
echo "--- (B) ép HSIL, ASCH không giới hạn"
python -u $S/ablation_study/t90_group_tree.py --cfg flat_allR --bounds 1 --mix --mix_base flat_allR_b1 --mix_force HSIL ASCH --suffix _r1b --write 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a --line-buffered -E "^== mix|CHỌN|ÉP|Error|Traceback"
echo "=== bước 2/3: t51 τ=1 $(date +%T)"
for v in flat_allR flat_allR_b0.5 flat_allR_b1 flat_allR_b2 flat_allR_b3 mix mix_HSIL_ASCH; do
  r=$($T51 --preds ${P}_${v}_r1b --out t51_t107_$v 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "$v τ=1: $r   (v6 .2203, cổng .2253)"
done
echo "=== bước 3/3: AP từng lớp $(date +%T)"
python -u $S/ablation_study/t92_class_ap.py t51_t107_flat_allR t51_t107_flat_allR_b1 t51_t107_flat_allR_b2 t51_t107_mix t51_t107_mix_HSIL_ASCH 2>&1 | grep -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
