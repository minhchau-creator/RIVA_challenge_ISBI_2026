#!/bin/bash
# T116: sửa hậu xử lý theo T115 (CPU, ~15–25 phút). Mốc v6 t51 τ=1: merge 16, dedup 8 -> .2203 | cổng .2253
#  (1) bán kính gộp NHỎ HƠN 16 px (chưa từng thử; gộp 16 làm mất ENDO .881 -> .807, LSIL .972 -> .940, ASCH .911 -> .875) × dedup
#  (2) τ riêng (bias logit) cho ENDO / LSIL / HSIL — τ=1 làm recall ENDO .294 -> .101, LSIL .523 -> .273, HSIL .314 -> .210 (T115 B1)
S=src; V6=MS_bg_t90_flat_allR_cw0
T51="python -u $S/t51_submit.py --preds $V6 --topk 8 --alpha 1.25 --box 100 --gamma 1 --la_tau 1"
echo "=== (1) merge_px × dedup $(date +%T)"
$T51 --merge_px 0 6 8 10 12 14 16 20 --dedup 0 4 8 --out t51_t116_merge 2>&1 | grep -a -o -E "dedup=[0-9.]+|merge=[0-9.]+|mAP [0-9.]+ \| mAP50 [0-9.]+ \| mAP75 [0-9.]+" | paste -sd' ' | sed 's/ dedup=/\ndedup=/g'
for c in ENDO LSIL HSIL; do
  echo "=== (2) bias logit cho $c $(date +%T)"
  $T51 --merge_px 16 --dedup 8 --bias_cls $c --bias -1 -0.5 0 0.5 1 1.5 2 --out t51_t116_b_$c 2>&1 | grep -a -o -E "bias=[-0-9.]+|mAP [0-9.]+ " | paste -sd' ' | sed 's/ bias=/\nbias=/g'
done
echo "=== DONE $(date +%T)"
