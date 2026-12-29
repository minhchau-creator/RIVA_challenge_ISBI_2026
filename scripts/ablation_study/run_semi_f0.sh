#!/bin/bash
# SEMI fold 0 · bán giám sát thầy (EMA) – trò cho bộ phân loại v5 (UNI2-h + LoRA, head 9 lớp), tế bào KHÔNG nhãn = detection trên ảnh train cách GT > 33 px.
# Giống hệt lệnh train ms_bg gốc (--views ctx:224:224 --bg --neg_ratio 1 --sel_auc 1) + --semi. GPU ~1.5–2.5 giờ.
# CỔNG fold 0 (so với ms_bg fold 0: holdout macro-F1 .3779, val RIVA macro-F1 .3818, mAP val t51 .1907): holdout macro-F1 tăng VÀ t51 val >= .1907.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_semi_f0.sh > logs/semi_f0.log 2>&1 &
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; source "$REPO/configs/riva_env.sh"; S="$REPO/src"; W="$RIVA3_WORK"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${RIVA_CONDA_ENV:-riva}"; cd "$REPO"; source "$REPO/configs/riva_env.sh"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1; unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
SAVE=${SAVE:-ms_bgU}; EXTRA=${EXTRA:-}
echo "=== 1/3 train fold 0 ($SAVE, --semi $EXTRA) $(date +%T)"
python -u $S/t62_mslora.py --save $SAVE --views ctx:224:224 --bg --neg_ratio 1 --sel_auc 1 --semi $EXTRA --folds 0 2>&1 | grep -a --line-buffered -E "semi|fold 0 bước|-> fold|F1 từng lớp|OOF|Error|Traceback|memory"
echo "=== 2/3 predict val fold 0 $(date +%T)"
python -u $S/t62_mslora.py --save $SAVE --predict --pred_name ${SAVE^^}_f0 --splits val --folds 0 2>&1 | grep -a -E "nút|Error|Traceback"
echo "=== 3/3 t51 val (mốc ms_bg fold 0 = .1907) $(date +%T)"
python -u $S/t51_submit.py --preds ${SAVE^^}_f0 --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out t51_${SAVE}_f0 2>&1 | grep -a -E "mAP [0-9]"
python -u $S/ablation_study/t92_class_ap.py t51_${SAVE}_f0 2>&1 | grep -v -i -E "warn|pytree" | tail -n 12
echo "=== DONE SEMI f0 $(date +%T)"
