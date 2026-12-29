#!/bin/bash
# T169 — ablation bản cuối T167 (1 model đầu-cuối, hợp nhất Co-DETR w 0.1). Học lại full train 1500 bước, mỗi lần TẮT 1 thành phần.
#   Thứ tự ưu tiên: nhánh M / R / A (cờ --ablate mới) → head thầy → LoRA → từng loss. Nếu thiếu thời gian, cắt từ cuối danh sách.
#   Dùng lại cache mã hoá ban đầu của e2e_full (symlink, không ghi đè). Biến thể đã có file nộp tự bỏ qua → chạy lại được sau khi đứt.
#   ONLY=noM,noR bash ... : chỉ chạy vài biến thể.   NOSMOKE=1 : bỏ chạy thử đầu.
source "$(dirname "$0")/../_common.sh"; set -o pipefail
D="$W/t76/ms_bgT1"; CACHE="$D/e2e_full/cache_f0.npz"; ONLY=${ONLY:-}; T167="$SRC/stage3/train_end_to_end.py"
# Tham số chung cho mọi biến thể (w = 0,1).
COMMON="--init_fold 0 --save ms_bgT1 --base MS_bgT1 --w 0.1"
# Danh sách ablation, dạng 'tên|cờ tắt thành phần'.
VARIANTS=(
  "noM|--ablate m"
  "noR|--ablate r"
  "noA|--ablate a"
  "noAdv|--lr_head 0 --supcon 0 --conf_w 0"
  "noLoRA|--lr_lora 0"
  "noKL|--kl 0"
  "noSupCon|--supcon 0"
  "noConf|--conf_w 0"
  "noV5CE|--v5_w 0"
)
# Chạy thử trước để bắt lỗi.
if [ "${NOSMOKE:-0}" != 1 ]; then
  step "[0] chạy thử: --ablate mra, 4 ảnh, 20 bước (bắt lỗi trước vòng dài)"
  python -u "$T167" train $COMMON --enc ms_bgT1 --tag abl_smoke --steps 20 --ablate mra --limit_images 4 --eval_every 10 --log_every 5 --workers 2 --overwrite || { echo "!!! LỖI chạy thử, dừng"; exit 1; }
  python -u "$T167" predict $COMMON --tag abl_smoke --members full_i0 --name E2E_T169_SMOKE --limit_images 2 --overwrite || { echo "!!! LỖI predict thử, dừng"; exit 1; }
fi
# Train và dự đoán lần lượt từng biến thể; biến thể đã xong thì bỏ qua.
n=${#VARIANTS[@]}; i=0
for v in "${VARIANTS[@]}"; do
  i=$((i+1)); nm=${v%%|*}; ex=${v#*|}; TAG=abl_$nm; NAME=E2E_T169_$nm
  if [ -n "$ONLY" ] && [[ ",$ONLY," != *",$nm,"* ]]; then continue; fi
  if [ -f "$RIVA3_OUT/${NAME}_w0.1/results_final.csv" ]; then echo "[$i/$n] $nm đã xong, bỏ qua"; continue; fi
  mkdir -p "$D/$TAG"
  if [ -f "$CACHE" ] && [ ! -e "$D/$TAG/cache_f0.npz" ]; then ln -s "$CACHE" "$D/$TAG/cache_f0.npz"; fi
  step "[$i/$n] $nm — train full 1500 bước | $ex"
  [ -f "$D/$TAG/full_i0.pt" ] && echo "   đã có $D/$TAG/full_i0.pt, bỏ qua train" || \
  python -u "$T167" train $COMMON --enc ms_bgT1 --tag $TAG --steps 1500 $ex || { echo "!!! LỖI train $nm, sang biến thể sau"; continue; }
  step "[$i/$n] $nm — predict val + final, hợp nhất Co-DETR w 0.1"
  python -u "$T167" predict $COMMON --tag $TAG --members full_i0 --name $NAME || { echo "!!! LỖI predict $nm"; continue; }
done
# Lập bảng so với bản đầy đủ.
S="full=E2E_T167_FULL"
for v in "${VARIANTS[@]}"; do nm=${v%%|*}; [ -f "$W/stage4/pred_E2E_T169_$nm.csv" ] && S="$S $nm=E2E_T169_$nm"; done
step "Bảng val w 0.1 + bootstrap theo slide (200 lần), mốc = T167 đầy đủ | nguồn: $S"
python -u "$SRC/experiments/t160_fuse.py" --src $S --w_fixed 0.1 --ref full --nboot 200
echo "=== DONE T169 $(date +%T) | file nộp: $RIVA3_OUT/E2E_T169_*_w0.1/results_final.csv"
