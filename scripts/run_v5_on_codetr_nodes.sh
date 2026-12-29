#!/bin/bash
# STAGE 2 · BƯỚC 2.3: chạy v5 (5 fold) trên nút top1 (nodes_top1.csv) -> trung bình 5 fold -> chọn nút đại diện (keepers.csv, members.csv).
# Nút train giữ nguyên (RT-DETR, dự đoán OOF pred_MS_bg_oofall của bước 2.2). Chạy trên GPU (cuda).
#   nohup bash scripts/run_v5_on_codetr_nodes.sh > logs/stage2_v5_codetr.log 2>&1 &     (stage2_classify.sh gọi file này ở bước 2.3)
source "$(dirname "$0")/_common.sh"; set -o pipefail
S2A="$SRC/stage2/stage_2a_uni2h_lora"
W=${RIVA3_WORK:?thiếu RIVA3_WORK}; SV=ms_bgT1; B=MS_bgT1
# Thiết bị chạy v5 (đổi thành cpu nếu không có GPU; rất chậm, vài giờ).
DEV=cuda
echo "== thiết bị $DEV   $(date +%H:%M)"
[ -f "$W/nodes_top1.csv" ] || { echo "!! chưa có nodes_top1.csv (chạy scripts/run_codetr.sh trước)"; exit 1; }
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
  python -u "$S2A/predict_uni2h_lora.py" --save $SV --nodes nodes_top1.csv --pred_name ${B}_f$f --splits val test --folds $f --device $DEV 2>&1 \
    | stdbuf -oL tr '\r' '\n' | grep --line-buffered -a -E "mAP|->|Error|Traceback|it/s|s/it|%\|" \
    | awk '/it\/s|s\/it|%\|/ { if (n++ % 20) next } { print; fflush() }' || exit 1          # tiến độ trực tiếp (1/20 dòng tqdm)
done
[ -f "$W/stage4/pred_$B.csv" ] || python -u "$S2A/average_fold_predictions.py" --name $B || exit 1
# [2] Chọn nút đại diện: nút train từ pred_MS_bg_oofall (RT-DETR, OOF), nút val / test từ pred_$B (Co-DETR).
echo "== [2] chọn nút -> t76/$SV/{keepers,members}.csv   $(date +%H:%M)"
python -u "$S2A/node_selection.py" --save $SV --oof MS_bg_oofall --base $B || exit 1
# [3] (tuỳ chọn, DUMP_Z=1) xuất z của mọi nút — chỉ thí nghiệm T172 cần, mô hình cuối không dùng.
if [ "${DUMP_Z:-0}" = 1 ]; then
  RT=""; [ -f "$W/t76/ms_bgC/z_train.npy" ] && RT="--reuse_train ms_bgC"
  echo "== [3] xuất z của mọi nút $RT   $(date +%H:%M)"
  python -u "$S2A/export_node_embeddings.py" --save $SV $RT --eval_bs ${EVAL_BS:-32} --device $DEV 2>&1 \
    | grep --line-buffered -a -E "z_train|=== fold|^->|!!|Error|Traceback" || exit 1
fi
echo "=== DONE v5 trên nút Co-DETR + chọn nút $(date +%H:%M)"
