#!/bin/bash
# T158 = v5' + CONTRASTIVE CẶP ĐIỂM (ý thầy, cách B), chỉ fold 0, so với v5' fold 0 (ms_v5s) CÙNG máy / cùng cấu hình -> khác biệt = chỉ contrastive.
#   Cặp (điểm GT q, điểm 'kiểu DETR' p), cùng phép lật / màu: p TRONG nhân đúng (mask NuClick, point prompt tại q) = DƯƠNG (kéo z(p) gần z(q)),
#   p ở nhân hàng xóm / ngoài nhân = ÂM (đẩy xa ≥ biên). Loss contrastive trên embedding UNI2-h -> gradient vào LoRA. Crop p KHÔNG có CE.
#   nohup bash scripts/experiments/run_t158.sh > logs/t158.log 2>&1 &
source "$(dirname "$0")/../_common.sh"; set -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SHIFT=${SHIFT:-8}; RARE=${RARE:-1.5}; MAXH=${MAX_HOURS:-6.5}; MIN_FREE=${MIN_FREE:-5000}
PW=${PAIR_W:-0.1}; PM=${PAIR_MARGIN:-1.0}; PMASK=${PAIR_MASK:-nuclick}; BUNDLE=${BUNDLE:-$HOME/riva/monai_bundles}
SV=${SV:-ms_t158}; B=${SV^^}T1                                               # pred_MS_T158T1_f0
C="--topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"
[ -f "$W/nodes_top1.csv" ] || { echo "!! thiếu $W/nodes_top1.csv"; exit 1; }
[ -f "$W/stage4/pred_MS_V5ST1_f0.csv" ] || echo "!! chưa có pred_MS_V5ST1_f0.csv (v5' fold 0) -> phần so sánh sẽ thiếu mốc v5'"
unset RIVA_FOLD_MAP
python -c "import sys, collections; sys.path.insert(0, '$SRC/stage1'); from config import load_annotations; from t18_match_nodes import assign_folds; fo = assign_folds(load_annotations()); print('== số ảnh / fold:', sorted(collections.Counter(v for v in fo.values() if v >= 0).items()), '(phải là 165/171/159/176/157)')" || exit 1
echo "== T158 $SV | v5' (dịch <= $SHIFT px, hiếm x $RARE) + contrastive cặp điểm w $PW biên $PM, nhân đúng = $PMASK | max $MAXH giờ   $(date +%H:%M)"

while true; do                                                               # GPU dùng chung: chờ đủ bộ nhớ trống
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$FREE" -ge "$MIN_FREE" ] && { echo "   GPU trống $FREE MiB -> chạy"; break; }
  echo "   GPU trống $FREE MiB < $MIN_FREE -> chờ 5 phút ($(date +%H:%M))"; sleep 300
done

if [ "$PMASK" = nuclick ]; then
  step "mask NuClick (point prompt) tại mọi điểm GT train -> $W/t158_nuclick"
  python -u "$SRC/stage2/t158_nuclick_masks.py" --bundle "$BUNDLE" 2>&1 | grep -a --line-buffered -E "NuClick|->|Error|Traceback" || exit 1
fi

if [ ! -f "$W/$SV/fold0.pt" ]; then
  step "train $SV fold 0"
  python -u "$SRC/stage2/t62_mslora.py" --save $SV --views ctx:224:224 --bg --neg_ratio 1 --sel_auc 1 --shift_px $SHIFT --shift_rare $RARE \
    --pair_con $PW --pair_margin $PM --pair_mask $PMASK --bs ${BS:-8} --accum ${ACCUM:-4} --max_hours $MAXH --folds 0 2>&1 \
    | grep -a --line-buffered -E "v5'|T158|contrastive|fold 0 bước|-> fold|F1 từng lớp|max_hours|Error|Traceback|memory|CUDA out"
  [ -f "$W/$SV/fold0.pt" ] || { echo "!! không ra checkpoint (xem lỗi phía trên)"; exit 1; }
fi

step "dự đoán nút top1 (val / test) bằng fold 0"
if [ ! -f "$W/stage4/pred_${B}_f0.csv" ]; then
  python -u "$SRC/stage2/t62_mslora.py" --save $SV --nodes nodes_top1.csv --predict --pred_name ${B}_f0 --splits val test --folds 0 2>&1 \
    | stdbuf -oL tr '\r' '\n' | grep --line-buffered -a -E "nút|->|Error|Traceback|it/s|s/it" | awk '/it\/s|s\/it/ { if (n++ % 20) next } { print; fflush() }'
fi
[ -f "$W/stage4/pred_${B}_f0.csv" ] || { echo "!! predict lỗi"; exit 1; }

step "so t51 val (cùng nút top1, chỉ fold 0, cấu hình v6): v5 gốc | v5' | T158"
for n in MS_bgT1_f0 MS_V5ST1_f0 ${B}_f0; do
  [ -f "$W/stage4/pred_$n.csv" ] || { echo "-- $n: thiếu, bỏ qua"; continue; }
  echo "-- $n"; python -u "$SRC/stage3/t51_submit.py" --preds $n $C --out t158_cmp_$n 2>&1 | grep -a -E "mAP [0-9]|Error|Traceback"
done
echo "   (mốc fold giữ lại v5' fold 0: macro-F1 0.3871, val RIVA F1 0.3822; t51 val v5' 0.2088, v5 gốc 0.2031)"
step "DONE t158"
