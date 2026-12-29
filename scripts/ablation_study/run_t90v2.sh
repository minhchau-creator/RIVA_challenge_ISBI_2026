#!/bin/bash
# t90 v2: AP từng lớp + chuẩn hoá theo ảnh (R, I) + lưới trọng số lớp cw_pow x τ. Chỉ CPU, ~15-20 phút.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t90v2.sh > logs/t90v2.log 2>&1 &
S=src; T90=$S/ablation_study/t90_group_tree.py
T51="python -u $S/t51_submit.py --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1"
CFGS="flat_all flat_allR flat_allI flat_allRI"

echo "=== bước 1/4: mốc v5 τ=1 $(date +%T)"
$T51 --preds MS_bg --la_tau 1 --out t51_v5_tau1 2>&1 | grep -a -o -E "mAP [0-9.]+ " | sed 's/^/v5 tau 1: /'

echo "=== bước 2/4: t90 lưới cw_pow 0 / 0.5 / 1 $(date +%T)"
for cw in 0 0.5 1; do
  sfx=_cw${cw/./}
  python -u $T90 --cfg $CFGS --cw_pow $cw --suffix $sfx --write 2>&1 | grep -a --line-buffered -E "^==|^v5:|Error|LỖI"
done

echo "=== bước 3/4: t51 (36 lần, mỗi lần ~10 s) $(date +%T)"
for cw in 0 0.5 1; do for c in $CFGS; do for t in 0 0.5 1; do
  n=${c}_cw${cw/./}
  r=$($T51 --preds MS_bg_t90_$n --la_tau $t --out t51_t90_${n}_tau$t 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*")
  echo "$n tau $t: $r"
done; done; done

echo "=== bước 4/4: AP từng lớp (τ=1) $(date +%T)"
python -u $S/ablation_study/t92_class_ap.py t51_v5_tau1 $(for cw in 0 0.5 1; do for c in $CFGS; do echo -n "t51_t90_${c}_cw${cw/./}_tau1 "; done; done)
echo "=== DONE $(date +%T)"
