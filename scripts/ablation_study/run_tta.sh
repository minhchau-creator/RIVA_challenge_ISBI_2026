#!/bin/bash
# Ưu tiên 1 — v8 + TTA (4 phép: đồng nhất / xoay 180 / lật / lật + xoay 180) cho v5, rồi dựng lại v6 (t90) và hậu xử lý v8. GPU ~5–7 giờ (chạy qua đêm).
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_tta.sh > logs/tta.log 2>&1 &
S=src
set -e
for f in 0 1 2 3 4; do
  echo "=== predict TTA fold $f (val + test) $(date +%T)"
  python -u $S/t62_mslora.py --save ms_bg --predict --pred_name MS_bgT_f$f --splits val test --folds $f --tta --tta_n 4 2>&1 | grep -a -E "nút|Error|Traceback"
done
python -u $S/ablation_study/t123_avg_folds.py --name MS_bgT
echo "=== predict TTA OOF train $(date +%T)"
python -u $S/t62_mslora.py --save ms_bg --predict --oof --oof_all --pred_name MS_bgT_oofall --splits train --tta --tta_n 4 2>&1 | grep -a -E "nút|--oof|Error|Traceback"
echo "=== t90 (v6) trên đặc trưng TTA $(date +%T)"
python -u $S/ablation_study/t90_group_tree.py --cfg flat_allR --oof MS_bgT_oofall --base MS_bgT --base_fold "MS_bgT_f{f}" --suffix _cw0 --write 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a -E "^==|^v5:|Error|Traceback"
echo "=== t51 hậu xử lý v8 $(date +%T)"
set +e
python -u $S/t51_submit.py --preds MS_bgT_t90_flat_allR_cw0 --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 20 --gamma 1 --la_tau 1 --alpha_cls ENDO:0.5 INFL:0.5 LSIL:0.75 NILM:0.75 --gamma_cls HSIL ASCH --gamma_c 2.5 --out t51_v8_tta 2>&1 | grep -a -E "mAP [0-9]|final:"
echo "   (v8 không TTA: val .2287, final 0.17762) | file nộp: outputs/pipeline_3/t51_v8_tta/results_final.csv"
python -u $S/ablation_study/t92_class_ap.py t51_m3_all t51_v8_tta 2>&1 | grep -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
