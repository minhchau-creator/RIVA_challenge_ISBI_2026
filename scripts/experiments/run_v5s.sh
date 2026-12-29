#!/bin/bash
# v5' (ý thầy, bước 1): fine-tune UNI2-h + LoRA với crop DỊCH NGẪU NHIÊN quanh điểm GT (đĩa bán kính SHIFT px, lớp hiếm ENDO/ASCUS/ASCH/SCC x RARE)
#     -> mô phỏng lệch tâm của detector lúc test (top1: trung vị ~4.4 px) thay vì crop luôn đúng tâm GT như v5 (ms_bgC).
#     Mọi thứ khác GIỐNG HỆT v5 (ctx:224, --bg, neg_ratio 1, sel_auc 1, bs 8 x accum 4) -> khác biệt = chỉ augment dịch.
#   PART=smoke : train fold 0 -> dự đoán nút top1 val -> so t51 val với ms_bgC fold 0 trên CÙNG nút (kiểm tra bộ nhớ GPU + hướng đi). ~2–3 giờ.
#   PART=all   : train đủ 5 fold (bỏ fold đã có) -> OOF train -> nút top1 -> t76 dump -> v6 LightGBM 5 seed -> T134 -> conf maxnorm. ~12–15 giờ.
#   PART=smoke nohup bash scripts/experiments/run_v5s.sh > logs/v5s_smoke.log 2>&1 &
source "$(dirname "$0")/../_common.sh"; set -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PART=${PART:-smoke}; SHIFT=${SHIFT:-8}; RARE=${RARE:-1.5}; MAXH=${MAX_HOURS:-3.5}; MIN_FREE=${MIN_FREE:-4000}
SV=${SV:-ms_v5s}; P=${SV^^}; B=${P}T1; TAG=S                                # MS_V5S_oofall, MS_V5ST1_f0..4, MS_V5ST1_t90_flat_allR_lgbmS_mean
C="--topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"
[ -f "$W/nodes_top1.csv" ] || { echo "!! thiếu $W/nodes_top1.csv (nút top1)"; exit 1; }
unset RIVA_FOLD_MAP                                                          # cùng cách chia với ms_bgC / nodes.csv (sklearn bio-lab), như run_group_loss.sh
python -c "import sys, collections; sys.path.insert(0, '$SRC/stage1'); from config import load_annotations; from t18_match_nodes import assign_folds; fo = assign_folds(load_annotations()); print('== số ảnh / fold:', sorted(collections.Counter(v for v in fo.values() if v >= 0).items()), '(phải là 165/171/159/176/157 như ms_bgC)')" || exit 1
echo "== v5' $SV | PART=$PART | dịch <= $SHIFT px, lớp hiếm x $RARE | max $MAXH giờ / fold   $(date +%H:%M)"

wait_gpu() {                                                                 # GPU dùng chung: chờ đủ bộ nhớ trống
  while true; do
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$FREE" -ge "$MIN_FREE" ] && { echo "   GPU trống $FREE MiB -> chạy"; return; }
    echo "   GPU trống $FREE MiB < $MIN_FREE -> chờ 5 phút ($(date +%H:%M))"; sleep 300
  done
}
train_fold() {
  [ -f "$W/$SV/fold$1.pt" ] && { echo "   fold $1 đã có -> bỏ qua"; return 0; }
  wait_gpu; step "train $SV fold $1"
  python -u "$SRC/stage2/t62_mslora.py" --save $SV --views ctx:224:224 --bg --neg_ratio 1 --sel_auc 1 --shift_px $SHIFT --shift_rare $RARE \
    --bs ${BS:-8} --accum ${ACCUM:-4} --max_hours $MAXH --folds $1 2>&1 \
    | grep -a --line-buffered -E "v5'|fold $1 bước|-> fold|F1 từng lớp|Error|Traceback|memory|CUDA out"
  [ -f "$W/$SV/fold$1.pt" ] || { echo "!! fold $1 không ra checkpoint (xem lỗi phía trên)"; exit 1; }
}
pred_top1() {
  [ -f "$W/stage4/pred_${B}_f$1.csv" ] && { echo "   pred fold $1 đã có"; return 0; }
  python -u "$SRC/stage2/t62_mslora.py" --save $SV --nodes nodes_top1.csv --predict --pred_name ${B}_f$1 --splits val test --folds $1 2>&1 \
    | stdbuf -oL tr '\r' '\n' | grep --line-buffered -a -E "nút|->|Error|Traceback|it/s|s/it" | awk '/it\/s|s\/it/ { if (n++ % 20) next } { print; fflush() }'
  [ -f "$W/stage4/pred_${B}_f$1.csv" ] || { echo "!! predict fold $1 lỗi"; exit 1; }
}

if [ "$PART" = smoke ]; then
  train_fold 0
  step "dự đoán nút top1 (val / test) bằng fold 0"; pred_top1 0
  [ -f "$W/stage4/pred_MS_bgT1_f0.csv" ] || { echo "!! thiếu pred_MS_bgT1_f0.csv (v5 gốc trên nút top1) để so"; exit 1; }
  step "so t51 val (cùng nút top1, chỉ fold 0, cấu hình v6: α1.25 γ1 τ1 k8): v5 gốc vs v5'"
  for n in MS_bgT1_f0 ${B}_f0; do
    echo "-- $n"; python -u "$SRC/stage3/t51_submit.py" --preds $n $C --out v5s_cmp_$n 2>&1 | grep -a -E "mAP [0-9]|Error|Traceback"
  done
  step "DONE smoke"; exit 0
fi

for f in 0 1 2 3 4; do train_fold $f; done
step "OOF ảnh train (nút RT-DETR, như v5) -> pred_${P}_oofall"
[ -f "$W/stage4/pred_${P}_oofall.csv" ] || python -u "$SRC/stage2/t62_mslora.py" --save $SV --predict --oof --oof_all --pred_name ${P}_oofall --splits train 2>&1 | grep -a -E "nút|Error|Traceback"
[ -f "$W/stage4/pred_${P}_oofall.csv" ] || { echo "!! OOF lỗi"; exit 1; }
step "dự đoán nút top1 từng fold"; for f in 0 1 2 3 4; do pred_top1 $f; done
python -u "$SRC/stage2/t123_avg_folds.py" --name $B || exit 1
step "t76 dump (mã hoá lại z train bằng v5')"
python -u "$SRC/stage2/t76_gnn_context.py" dump --save $SV --oof ${P}_oofall --base $B --eval_bs ${EVAL_BS:-32} 2>&1 \
  | grep --line-buffered -a -E "^train|^eval|z_train|dump fold|^->|!!|Error|Traceback" || exit 1
step "v6 LightGBM 5 seed"
SAVE=$SV BASE=$B OOF=${P}_oofall TAG=$TAG ENGINES=lgbm bash "$REPO/scripts/experiments/exp_seeds.sh" 2>&1 | grep -a -E "t51 val|seed|Error|Traceback|engine|lgbm"
PRED=${B}_t90_flat_allR_lgbm${TAG}_mean; [ -f "$W/stage4/pred_$PRED.csv" ] || { echo "!! thiếu pred_$PRED.csv"; exit 1; }
step "T134 objectness (Tier66)"
python -u "$SRC/stage3/t134_objectness.py" --pred $PRED --tier66 2>&1 | grep -a -v "tier66 [0-9]*[1-9] ảnh" || exit 1
step "file nộp: conf cũ (so 0.19864) + maxnorm (so 0.20663)"
python -u "$SRC/stage3/t51_submit.py" --preds ${PRED}_objg --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 0.5 --la_tau 1 --out v5s_objg 2>&1 | grep -a -E "mAP [0-9]|final:|Error|Traceback"
V6_PRED=$PRED T150_PREFIX=v5s python -u "$SRC/experiments/t149_v6_conf.py" --write v6objg:maxnorm:1.25:0.5:1:8 v6:maxnorm:1.25:1:1:8
echo "File nộp:"
echo "   $RIVA3_OUT/v5s_objg/results_final.csv                          (conf cũ, so 0.19864)"
echo "   $RIVA3_OUT/v5s_v6objg_maxnorm_a1.25_g0.5_t1.0_k8/results_final.csv   (maxnorm, so 0.20663)"
echo "   $RIVA3_OUT/v5s_v6_maxnorm_a1.25_g1.0_t1.0_k8/results_final.csv       (maxnorm chưa T134)"
step "DONE v5s all"
