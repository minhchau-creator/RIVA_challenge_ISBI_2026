#!/bin/bash
# Ưu tiên 2 — CONCH gia sư (thử fold 0): v5 (ms_bg) + nhiệm vụ phụ đoán 39 thuộc tính CONCH (MSE, trọng số 0.1); test KHÔNG cần CONCH. GPU ~1 giờ.
# Mốc ms_bg fold 0: holdout macro-F1 .3779, val macro-F1 .3818, t51 val τ=1 .1907.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_tutor_f0.sh > logs/tutor_f0.log 2>&1 &
S=src
set -e
python -u $S/t62_mslora.py --save ms_bgK --views ctx:224:224 --bg --neg_ratio 1 --sel_auc 1 --tutor --tutor_w 0.1 --folds 0 2>&1 | grep -a -E "tutor|fold 0 bước|-> fold|F1 từng lớp|OOF|Error|Traceback"
python -u $S/t62_mslora.py --save ms_bgK --predict --pred_name MS_bgK_f0 --splits val --folds 0 2>&1 | grep -a -E "nút|Error|Traceback"
set +e
python -u $S/t51_submit.py --preds MS_bgK_f0 --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out t51_tutor_f0 2>&1 | grep -a -E "mAP [0-9]"
python -u $S/ablation_study/t92_class_ap.py t51_msbg_f0 t51_tutor_f0 2>&1 | grep -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
