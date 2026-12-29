#!/bin/bash
# THỬ NGHIỆM 2a · bán giám sát thầy (EMA) – trò cho v5, FOLD 0 (Kaggle T4: ~8–15 giờ; chạy bằng "Save Version -> Run All" để chạy nền).
# Giống hệt lệnh train ms_bg gốc (--views ctx:224:224 --bg --neg_ratio 1 --sel_auc 1) + --semi. Tế bào không nhãn = detection RT-DETR trên ảnh train cách GT > 33 px.
# So với MỐC v5 fold 0 (MS_bg_f0, từ server) trên CÙNG nút RT-DETR của val (val SẠCH): mAP t51 (hậu xử lý v6) + AP từng lớp.
# CỔNG: holdout fold 0 macro-F1 > .3779 (ms_bg f0) VÀ mAP val > mốc -> mới đáng chạy 5 fold.
# Chạy từ gốc repo:  bash scripts/experiments/exp2a_semi_f0.sh            (biến: SAVE=ms_bgU  EXTRA="--tau 0.9 ..."  BS=8 ACCUM=4 BS_U=4 MAX_HOURS=9.5 [dừng train để kịp predict trong 12 giờ Kaggle])
source "$(dirname "$0")/../_common.sh"; set -e
SAVE=${SAVE:-ms_bgU}; P=${SAVE^^}_f0
[ -f "$RIVA_UNI2_DIR/pytorch_model.bin" ] || { echo "LỖI: chưa có UNI2-h ở $RIVA_UNI2_DIR (chạy src/experiments/get_uni2.py)"; exit 1; }
python -c "import torch; print('GPU', torch.cuda.get_device_name(0), '| bf16 phần cứng' if torch.cuda.get_device_capability()[0] >= 8 else '| fp16 + GradScaler')"
step "1/4 mốc: v5 fold 0 gốc (MS_bg_f0) trên val"
python -u "$SRC/stage3/t51_submit.py" --preds MS_bg_f0 --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out exp_base_f0 2>&1 | grep -a -E "mAP [0-9]"
step "2/4 train $SAVE fold 0 (--semi $EXTRA)"
[ -f "$W/$SAVE/fold0.pt" ] || python -u "$SRC/stage2/t62_mslora.py" --save $SAVE --views ctx:224:224 --bg --neg_ratio 1 --sel_auc 1 --semi $EXTRA \
  --bs ${BS:-8} --accum ${ACCUM:-4} --bs_u ${BS_U:-4} --max_hours ${MAX_HOURS:-9.5} --folds 0 2>&1 | grep -a --line-buffered -E "semi|fold 0 bước|-> fold|F1 từng lớp|OOF|Error|Traceback|memory"
step "3/4 predict val fold 0 trên nút RT-DETR (nodes.csv)"
python -u "$SRC/stage2/t62_mslora.py" --save $SAVE --predict --pred_name $P --splits val --folds 0 2>&1 | grep -a -E "nút|Error|Traceback"
step "4/4 so sánh (mốc ms_bg fold 0: holdout macro-F1 .3779, val t51 ≈ .1907)"
python -u "$SRC/stage3/t51_submit.py" --preds $P --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out exp_${SAVE}_f0 2>&1 | grep -a -E "mAP [0-9]"
python -u "$SRC/stage3/t92_class_ap.py" exp_base_f0 exp_${SAVE}_f0 2>&1 | grep -v -i -E "warn|pytree" | tail -n 12
step "DONE 2a"
