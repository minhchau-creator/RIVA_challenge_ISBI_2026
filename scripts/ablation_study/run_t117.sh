#!/bin/bash
# T117: GỘP CÓ XÉT NHÂN (M1b). T116: gộp rộng hơn tốt hơn (16 -> 20: .2203 -> .2215) dù gộp làm mất tế bào thật trong cụm (ENDO −7 điểm)
#   -> gộp RỘNG nhưng KHÔNG gộp 2 detection nằm trên 2 nhân CellposeSAM khác nhau. CPU, ~10 phút. Mốc v6 .2203 | cổng .2253
S=src; V6=MS_bg_t90_flat_allR_cw0
T51="python -u $S/t51_submit.py --preds $V6 --topk 8 --alpha 1.25 --box 100 --gamma 1 --la_tau 1 --dedup 8"
for r in 0 4 6 8 10; do
  echo "=== merge_nuc=$r (0 = gộp thường) $(date +%T)"
  $T51 --merge_px 16 20 24 28 32 --merge_nuc $r --out t51_t117_nuc$r 2>&1 | grep -a -o -E "merge_nuc: .*|merge=[0-9.]+|mAP [0-9.]+ \| mAP50 [0-9.]+ \| mAP75 [0-9.]+" | paste -sd' ' | sed 's/ merge=/\nmerge=/g'
done
echo "=== DONE $(date +%T)"
