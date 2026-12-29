#!/bin/bash
# T118 (M3): số mũ RIÊNG THEO LỚP trong conf = det^α · p(c) · p_tb^γ. T115: ENDO / SCC có điểm det thấp (60 % / 43 % trong top-50 của ảnh)
#   -> có thể det^1.25 đang phạt tế bào thật của các lớp này. Gốc: v6 + gộp 20 px (.2215). CPU, ~10 phút.
S=src; V6=MS_bg_t90_flat_allR_cw0
T51="python -u $S/t51_submit.py --preds $V6 --topk 8 --alpha 1.25 --box 100 --gamma 1 --la_tau 1 --dedup 8 --merge_px 20"
echo "=== gốc (gộp 20) $(date +%T)"; $T51 --out t51_t118_base 2>&1 | grep -a -o -E "mAP [0-9.]+ " | head -n 1
for c in ENDO SCC HSIL ASCH LSIL INFL NILM; do
  for al in 0.5 0.75 1.0 1.75 2.5; do
    r=$($T51 --alpha_cls $c:$al --out t51_t118_a 2>&1 | grep -a -o -E "mAP [0-9.]+ " | head -n 1); echo "α[$c]=$al: $r"
  done
  r=$($T51 --gamma_cls $c --gamma_c 0.5 1.5 2.5 --out t51_t118_g 2>&1 | grep -a -o -E "γ_$c=[0-9.]+: mAP [0-9.]+" | paste -sd' '); echo "γ[$c]: $r"
done
echo "=== DONE $(date +%T)"
