#!/bin/bash
# M3b / M3c quanh v8 (val .2287, final 0.17762). Lợi trên final đến từ α LSIL / NILM .75 -> quét kỹ quanh đó; M3c: α CHUNG thấp hơn. CPU ~5 phút.
S=src; P=MS_bg_t90_flat_allR_cw0
B="--preds $P --topk 8 --box 100 --dedup 8 --merge_px 20 --gamma 1 --la_tau 1 --gamma_cls HSIL ASCH --gamma_c 2.5 --out t51_t122"
run() { r=$(python -u $S/t51_submit.py $B "$@" 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*" | head -n 1); echo "$*: $r"; }
echo "=== M3b: α LSIL (NILM .75, ENDO / INFL .5)"
for x in 0.5 0.6 0.75 0.9 1.0; do run --alpha 1.25 --alpha_cls ENDO:0.5 INFL:0.5 NILM:0.75 LSIL:$x; done
echo "=== M3b: α NILM (LSIL .75)"
for x in 0.5 0.6 0.9 1.0; do run --alpha 1.25 --alpha_cls ENDO:0.5 INFL:0.5 LSIL:0.75 NILM:$x; done
echo "=== M3b: α INFL (LSIL, NILM .75)"
for x in 0.6 0.75 1.0 1.25; do run --alpha 1.25 --alpha_cls ENDO:0.5 LSIL:0.75 NILM:0.75 INFL:$x; done
echo "=== M3c: α CHUNG (không α riêng)"
for x in 0.75 0.9 1.0 1.1 1.25; do run --alpha $x; done
echo "=== M3c: α chung + giữ α cao cho nhóm cao độ (HSIL, ASCH, SCC 1.25)"
for x in 0.75 0.9 1.0; do run --alpha $x --alpha_cls HSIL:1.25 ASCH:1.25 SCC:1.25; done
echo "=== DONE"
