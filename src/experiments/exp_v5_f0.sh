#!/bin/bash
# Train v5 FOLD 0 với tuỳ chọn EXTRA, rồi so trên val (nút RT-DETR, val SẠCH). Kaggle T4 ~4-7 giờ -> chạy bằng Save Version.
#   mốc cùng phần cứng:  SAVE=ms_bgT0 EXTRA=""                          bash src/experiments/exp_v5_f0.sh
#   SupCon mềm:          SAVE=ms_bgSS EXTRA="--supcon 0.1 --supcon_soft" bash src/experiments/exp_v5_f0.sh
# Giống lệnh train ms_bg gốc (--views ctx:224:224 --bg --neg_ratio 1 --sel_auc 1), batch 8 x accum 4. In: holdout macro-F1 + F1 từng lớp, mAP val t51 + AP từng lớp.
source "$(dirname "$0")/../_common.sh"; set -e
SAVE=${SAVE:?đặt SAVE=...}; P=${SAVE^^}_f0
[ -f "$RIVA_UNI2_DIR/pytorch_model.bin" ] || { echo "LỖI: chưa có UNI2-h ở $RIVA_UNI2_DIR (chạy src/experiments/get_uni2.py)"; exit 1; }
python -c "import torch; print('GPU', torch.cuda.get_device_name(0))"
step "1/3 train $SAVE fold 0 ($EXTRA)"
[ -f "$W/$SAVE/fold0.pt" ] || python -u "$SRC/stage2/t62_mslora.py" --save $SAVE --views ctx:224:224 --bg --neg_ratio 1 --sel_auc 1 $EXTRA \
  --bs ${BS:-8} --accum ${ACCUM:-4} --max_hours ${MAX_HOURS:-9.5} --folds 0 2>&1 | grep -a --line-buffered -E "fold 0 bước|-> fold|F1 từng lớp|OOF|Error|Traceback|memory"
step "2/3 predict val fold 0 trên nút RT-DETR"
python -u "$SRC/stage2/t62_mslora.py" --save $SAVE --predict --pred_name $P --splits val --folds 0 2>&1 | grep -a -E "nút|Error|Traceback"
step "3/3 mAP val (hậu xử lý v6) + AP từng lớp"
python -u "$SRC/stage3/t51_submit.py" --preds $P --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out exp_${SAVE}_f0 2>&1 | grep -a -E "mAP [0-9]"
python -u "$SRC/stage3/t92_class_ap.py" exp_${SAVE}_f0 2>&1 | grep -v -i -E "warn|pytree" | tail -n 12
step "DONE $SAVE"
