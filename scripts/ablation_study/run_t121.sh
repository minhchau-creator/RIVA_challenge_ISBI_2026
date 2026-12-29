#!/bin/bash
# M6 riêng: chuyên gia HSIL có học rác (bg) + nhóm E — bản DUY NHẤT tăng cả CV (+.0013, 4/5) lẫn val (+.0008, AP HSIL +.006) trong T119.
# Áp lên v6 rồi chấm với hậu xử lý v8 (gộp 20 + α ENDO/INFL .5, LSIL/NILM .75 + γ HSIL, ASCH 2.5; val .2287, final 0.17762). CPU ~10 phút.
S=src
python -u $S/ablation_study/t119_class_experts.py --targets HSIL --kinds bg --feats E F --tag px3 --write 2>&1 | grep -a -E "^\[t119\]|HSIL|CHỌN|== px3|Error|Traceback"
V8="--topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 20 --gamma 1 --la_tau 1 --alpha_cls ENDO:0.5 INFL:0.5 LSIL:0.75 NILM:0.75"
for g in 1 2.5; do
  r=$(python -u $S/t51_submit.py --preds MS_bg_t90_px3 $V8 --gamma_cls HSIL ASCH --gamma_c $g --out t51_px3_v8_g$g 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "px3 + v8 (γ HSIL,ASCH=$g): $r   (v8 .2287)"
done
python -u $S/ablation_study/t92_class_ap.py t51_m3_all t51_px3_v8_g2.5 t51_px3_v8_g1 2>&1 | grep -v -i -E "warn|pytree"
echo "=== DONE"
