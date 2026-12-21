#!/bin/bash
# DETECTOR top1 · bước 2: phân loại CỦA MÌNH trên nút top1 (nodes_top1.csv): v5 5 fold -> t76 dump (chép z_train của ms_bgC) -> v6 LightGBM 5 seed -> t51.
# Nút train / OOF giữ nguyên (RT-DETR, MS_bg_oofall) như bản Co-DETR. GPU nếu trống >= MIN_FREE MiB, không thì CPU (chậm: vài giờ).
#   nohup bash src/experiments/run_top1_cls.sh > ~/riva/logs/top1_cls.log 2>&1 &
set -o pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$SRC:$SRC/stage0:$SRC/stage1:$SRC/stage2:$SRC/stage3${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # GPU dùng chung: đỡ phân mảnh bộ nhớ
W=${RIVA3_WORK:?thiếu RIVA3_WORK}; SV=ms_bgT1; B=MS_bgT1; MIN_FREE=${MIN_FREE:-5000}
# Có đủ GPU trống thì dùng GPU, không thì CPU.
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1); DEV=cpu
[ -n "$FREE" ] && [ "$FREE" -ge "$MIN_FREE" ] && DEV=cuda
echo "== GPU trống ${FREE:-?} MiB -> thiết bị $DEV   $(date +%H:%M)"
[ -f "$W/nodes_top1.csv" ] || { echo "!! chưa có nodes_top1.csv (chạy run_top1_det.sh trước)"; exit 1; }
# Tìm checkpoint v5 và tạo liên kết tới đó.
[ -L "$W/$SV" ] && [ ! -e "$W/$SV/fold0.pt" ] && rm -f "$W/$SV"                 # symlink hỏng của lần chạy trước
if [ ! -e "$W/$SV/fold0.pt" ]; then
  CKD=${CK_DIR:-}; for d in "$W/ms_bgC" "$W/ms_bg" $(dirname $(find -L "$W" "$HOME/riva" -maxdepth 4 -name fold0.pt -path "*ms_bg*" 2>/dev/null | grep -v -i -E "ss|semi|t0|bgu|bgT1" | head -1) 2>/dev/null); do
    [ -z "$CKD" ] && [ -f "$d/fold0.pt" ] && CKD=$d; done
  [ -n "$CKD" ] || { echo "!! không tìm thấy checkpoint v5 (fold0.pt … fold4.pt). Đặt CK_DIR=<thư mục chứa fold*.pt>"; exit 1; }
  ln -sfn "$(readlink -f "$CKD")" "$W/$SV"; echo "== checkpoint v5: $CKD"
fi
ls "$W/$SV"/fold{0,1,2,3,4}.pt >/dev/null || { echo "!! thiếu fold*.pt trong $W/$SV"; exit 1; }
# [1] Mỗi fold v5 dự đoán trên các nút.
for f in 0 1 2 3 4; do
  if [ -f "$W/stage4/pred_${B}_f$f.csv" ]; then echo "== [1] v5 fold $f: đã có"; continue; fi
  echo "== [1] v5 fold $f dự đoán nút top1 (val / test)   $(date +%H:%M)"
  python -u "$SRC/stage2/t62_mslora.py" --save $SV --nodes nodes_top1.csv --predict --pred_name ${B}_f$f --splits val test --folds $f --device $DEV 2>&1 \
    | stdbuf -oL tr '\r' '\n' | grep --line-buffered -a -E "mAP|->|Error|Traceback|it/s|s/it|%\|" \
    | awk '/it\/s|s\/it|%\|/ { if (n++ % 20) next } { print; fflush() }' || exit 1          # tiến độ trực tiếp (1/20 dòng tqdm)
done
python -u "$SRC/stage2/t123_avg_folds.py" --name $B || exit 1
# [2] Xuất đặc trưng z.
echo "== [2] t76 dump (z val / test; z train chép từ ms_bgC)   $(date +%H:%M)"
python -u "$SRC/stage2/t76_gnn_context.py" dump --save $SV --oof MS_bg_oofall --base $B --reuse_train ms_bgC --eval_bs ${EVAL_BS:-32} --device $DEV 2>&1 \
  | grep --line-buffered -a -E "^train|^eval|z_train|dump fold|^->|!!|Error|Traceback" || exit 1
# [3] Train head cây và tạo file nộp.
echo "== [3] v6 LightGBM 5 seed + t51   $(date +%H:%M)"
SAVE=$SV BASE=$B OOF=MS_bg_oofall TAG=T1 ENGINES=lgbm bash "$SRC/experiments/exp_seeds.sh"
echo "file nộp: $RIVA3_OUT/seeds_lgbmT1_mean/results_final.csv"
echo "=== DONE top1_cls $(date +%H:%M)"
