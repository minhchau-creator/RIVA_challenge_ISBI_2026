#!/bin/bash
# v9R = v8 với v5 train có TĂNG CƯỜNG NHUỘM RandStainNA (giữ L) — ms_bgR fold 0 là bản DUY NHẤT tăng cả holdout (+.017) lẫn val (+.006), chưa từng nộp final.
# Tự bỏ qua fold / file đã có. Sau đó: predict val + test từng fold -> gộp -> OOF train -> t76 dump (z mới) -> t90 -> t51 hậu xử lý v8.
# GPU ~6–8 giờ. Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_stainR_full.sh > logs/stainR_full.log 2>&1 &
S=src; W="$RIVA3_WORK"
set -e
miss=""; for f in 0 1 2 3 4; do [ -f $W/ms_bgR/fold$f.pt ] || miss="$miss $f"; done
echo "=== 1/6 train các fold còn thiếu:${miss:- (không, đã đủ 5 fold)} $(date +%T)"
if [ -n "$miss" ]; then
  python -u $S/t62_mslora.py --save ms_bgR --views ctx:224:224 --bg --neg_ratio 1 --sel_auc 1 --stain_p 0.8 --stain_mode randstainna --stain_keep_l --folds $miss 2>&1 | grep -a --line-buffered -E "stain_p|bước (1000|2000|3000)/|-> fold|F1 từng lớp|OOF|Error|Traceback"
fi
for f in 0 1 2 3 4; do
  if [ -f $W/stage4/pred_MS_bgR_f$f.csv ] && [ $(stat -c %Y $W/stage4/pred_MS_bgR_f$f.csv) -gt $(stat -c %Y $W/ms_bgR/fold$f.pt) ]; then echo "   đã có pred_MS_bgR_f$f.csv (mới hơn checkpoint) -> bỏ qua"; continue; fi
  echo "=== 2/6 predict fold $f (val + test) $(date +%T)"
  python -u $S/t62_mslora.py --save ms_bgR --predict --pred_name MS_bgR_f$f --splits val test --folds $f 2>&1 | grep -a --line-buffered -E "nút|Error|Traceback"
done
python -u $S/ablation_study/t123_avg_folds.py --name MS_bgR
echo "=== 3/6 predict OOF train $(date +%T)"
python -u $S/t62_mslora.py --save ms_bgR --predict --oof --oof_all --pred_name MS_bgR_oofall --splits train 2>&1 | grep -a --line-buffered -E "nút|--oof|Error|Traceback"
echo "=== 4/6 t76 dump (nút, hình thái, z mới) $(date +%T)"
python -u $S/t76_gnn_context.py dump --save ms_bgR --oof MS_bgR_oofall --base MS_bgR 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a --line-buffered -v -E "it/s|s/it|warn" | tail -n 20
echo "=== 5/6 t90 (head cây v6) $(date +%T)"
python -u $S/ablation_study/t90_group_tree.py --save ms_bgR --oof MS_bgR_oofall --base MS_bgR --base_fold "MS_bgR_f{f}" --cfg flat_allR --suffix _cw0 --write 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a --line-buffered -E "^==|^v5:|Error|Traceback"
set +e
echo "=== 6/6 t51 hậu xử lý v8 $(date +%T)"
python -u $S/t51_submit.py --preds MS_bgR_t90_flat_allR_cw0 --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 20 --gamma 1 --la_tau 1 --alpha_cls ENDO:0.5 INFL:0.5 LSIL:0.75 NILM:0.75 --gamma_cls HSIL ASCH --gamma_c 2.5 --out t51_v9_stainR 2>&1 | grep -a -E "mAP [0-9]|final:"
echo "   (v8: val .2287, final 0.17762) | file nộp: outputs/pipeline_3/t51_v9_stainR/results_final.csv"
python -u $S/ablation_study/t92_class_ap.py t51_m3_all t51_v9_stainR 2>&1 | grep -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
