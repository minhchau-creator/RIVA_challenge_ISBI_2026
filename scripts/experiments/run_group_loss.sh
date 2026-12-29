#!/bin/bash
# Ý TƯỞNG CỦA THẦY: loss theo NHÓM lớp trên head phẳng v5 (t62 --group_w, nhóm "advisor" = NILM | INFL | ENDO | vảy bất thường {ASCUS, LSIL, ASCH, HSIL, SCC} + nền).
# Cùng cấu hình train với ms_bg gốc (--views ctx:224:224 --bg --neg_ratio 1 --sel_auc 1, 3000 bước, batch hiệu dụng 32), chỉ thêm loss nhóm.
# CẦN GPU (train UNI2-h LoRA; 2080 Ti fp16). Hai giai đoạn:
#   PART=gate : train fold 0 (~2–4 giờ) -> v5 fold 0 dự đoán nút top1 val -> so t51 val với ms_bg fold 0 TRÊN CÙNG nút (pred_MS_bgT1_f0, val sạch).
#   PART=full : train fold 1–4 -> OOF train -> dự đoán nút top1 5 fold -> t76 dump (mã hoá lại z train) -> v6 LightGBM 5 seed -> T134 objg
#               -> so t51 val với bản 0.19864 (.2465) và in file nộp.
#   PART=gate nohup bash scripts/experiments/run_group_loss.sh > logs/group_gate.log 2>&1 &
# Tuỳ chọn: GW (trọng số, mặc định 0.3), SCHEME (advisor | lesion), BS / ACCUM (mặc định 4 x 8), MAX_HOURS (mỗi fold, mặc định 4), MIN_FREE (MiB, mặc định 8000).
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"
export PYTHONPATH="$SRC:$SRC/stage0:$SRC/stage1:$SRC/stage2:$SRC/stage3${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset RIVA_FOLD_MAP                                                              # fold theo nodes.csv, ĐÚNG cách chia của ms_bg / keepers ms_bgC
W=${RIVA3_WORK:?thiếu RIVA3_WORK}; PART=${PART:?đặt PART=gate hoặc PART=full}
GW=${GW:-0.3}; SCHEME=${SCHEME:-advisor}; SV=${SV:-ms_bgG${SCHEME:0:1}}; P=${SV^^}; PT=${P}T1; SVT=${SV}T1
BS=${BS:-4}; ACCUM=${ACCUM:-8}; MAXH=${MAX_HOURS:-4}; MIN_FREE=${MIN_FREE:-8000}
C51="--topk 8 --box 100 --dedup 8 --merge_px 16 --la_tau 1"
echo "== loss nhóm của thầy: $SV | --group_w $GW --group_scheme $SCHEME | batch $BS x $ACCUM | PART=$PART   $(date '+%d/%m %H:%M')"
gpu_ok() { local f; f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1); echo "   GPU trống ${f:-?} MiB (cần >= $MIN_FREE)"; [ -n "$f" ] && [ "$f" -ge "$MIN_FREE" ]; }
train_fold() {
  [ -f "$W/$SV/fold$1.pt" ] && { echo "== fold $1 đã train -> bỏ qua"; return 0; }
  gpu_ok || { echo "!! GPU không đủ trống -> DỪNG (không train trên CPU). Chạy lại sau, fold đã xong sẽ được bỏ qua"; exit 2; }
  echo "== train fold $1   $(date '+%d/%m %H:%M')"
  python -u "$SRC/stage2/t62_mslora.py" --save $SV --views ctx:224:224 --bg --neg_ratio 1 --sel_auc 1 --group_w $GW --group_scheme $SCHEME \
    --bs $BS --accum $ACCUM --max_hours $MAXH --folds $1 --device cuda 2>&1 \
    | grep -a --line-buffered -E "group_w|fold $1 bước|-> fold|F1 từng lớp|OOF|Error|Traceback|memory" || exit 1
  [ -f "$W/$SV/fold$1.pt" ] || { echo "!! fold $1 không ra checkpoint"; exit 1; }
}
pred_top1() {   # $1 = fold
  [ -f "$W/stage4/pred_${PT}_f$1.csv" ] && return 0
  echo "== v5 fold $1 dự đoán nút top1 (val / test)   $(date +%H:%M)"
  python -u "$SRC/stage2/t62_mslora.py" --save $SV --nodes nodes_top1.csv --predict --pred_name ${PT}_f$1 --splits val test --folds $1 --device cuda 2>&1 \
    | grep -a -E "nút|Error|Traceback" || exit 1
}
t51() { echo "== t51 $1"; shift; python -u "$SRC/stage3/t51_submit.py" "$@" 2>&1 | grep -a -E "mAP [0-9]|Error|Traceback" | sed -E 's/^.*: mAP/   mAP/'; }

if [ "$PART" = gate ]; then
  train_fold 0; pred_top1 0
  echo "== SO 1 FOLD (v5 fold 0, chưa head v6, nút top1, val sạch; α1.25 γ1)"
  t51 "ms_bg gốc fold 0" --preds MS_bgT1_f0 $C51 --alpha 1.25 --gamma 1 --out t51_gate_goc
  t51 "$SV (loss nhóm) fold 0" --preds ${PT}_f0 $C51 --alpha 1.25 --gamma 1 --out t51_gate_$SV
  echo "   -> loss nhóm hơn gốc >= +0.005: chạy PART=full; thua / hoà: dừng (ghi lại là đã thử)"
  echo "=== DONE group_gate $(date '+%d/%m %H:%M')"; exit 0
fi

for f in 0 1 2 3 4; do train_fold $f; done
gpu_ok || { echo "!! GPU không đủ trống cho phần dự đoán -> chạy lại sau"; exit 2; }
echo "== OOF ảnh train (nút RT-DETR) -> pred_${P}_oofall   $(date +%H:%M)"
[ -f "$W/stage4/pred_${P}_oofall.csv" ] || python -u "$SRC/stage2/t62_mslora.py" --save $SV --predict --oof --oof_all --pred_name ${P}_oofall --splits train --device cuda 2>&1 \
  | grep -a -E "nút|Error|Traceback" || exit 1
for f in 0 1 2 3 4; do pred_top1 $f; done
python -u "$SRC/stage2/t123_avg_folds.py" --name $PT || exit 1
echo "== t76 dump (mã hoá lại z train + val / test bằng model mới)   $(date +%H:%M)"
ln -sfn "$(readlink -f "$W/$SV")" "$W/$SVT"
python -u "$SRC/stage2/t76_gnn_context.py" dump --save $SVT --oof ${P}_oofall --base $PT --eval_bs ${EVAL_BS:-32} --device cuda 2>&1 \
  | grep --line-buffered -a -E "^train|^eval|dump fold|^->|!!|Error|Traceback" || exit 1
echo "== v6 LightGBM 5 seed   $(date +%H:%M)"
SAVE=$SVT BASE=$PT OOF=${P}_oofall TAG=G${SCHEME:0:1}T1 ENGINES=lgbm bash "$REPO/scripts/experiments/exp_seeds.sh" || exit 1
M=${PT}_t90_flat_allR_lgbmG${SCHEME:0:1}T1_mean
echo "== T134 chấm lại điểm det (objg)   $(date +%H:%M)"
python -u "$SRC/stage3/t134_objectness.py" --pred $M --tier66 2>&1 | grep -a -E "AUC|ghi điểm|-> pred|Error|Traceback" || exit 1
echo "== SO VỚI BẢN 0.19864 (val .2465, cùng nút top1, cùng hậu xử lý)"
t51 "$SV + v6 + objg (α1.25 γ0.5)" --preds ${M}_objg $C51 --alpha 1.25 --gamma 0.5 --out t51_${SV}_objg
echo "file nộp: $RIVA3_OUT/t51_${SV}_objg/results_final.csv   (nộp nếu val >= .2515, tức +0.005)"
echo "=== DONE group_full $(date '+%d/%m %H:%M')"
