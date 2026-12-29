#!/bin/bash
# T163 — NGỮ CẢNH ẢNH có làm hệ thống TỐT NHẤT (T160: Co-DETR + ý kiến phân loại) tốt hơn không? Thang bậc đặc trưng v6, CÙNG mọi thứ khác.
#   Ý kiến ghép vào Co-DETR = v6 LightGBM 5 seed trên nút top1, chỉ đổi nhóm đặc trưng:
#     vz    = v5 + z                     (KHÔNG ngữ cảnh)           <- mốc
#     vzA   = + A  (cỡ nhân so với trung vị ảnh, mật độ nhân / nút quanh tế bào)
#     vzR   = + R  (z và log p v5 trừ trung bình ẢNH)
#     vzAR  = + A + R                    (đủ ngữ cảnh, không hình thái tuyệt đối B)
#     allR  = + A + B + R                (v6 đã có: MS_bgT1_t90_flat_allR_lgbmT1_mean)
#   Đo: (1) CV 5 fold theo slide trên train (cv_gain so với v5), (2) val T160 w cố định, bootstrap theo slide so với vz. Không nộp final.
#   nohup bash scripts/experiments/run_t163.sh > logs/t163.log 2>&1 &
source "$(dirname "$0")/../_common.sh"; set -o pipefail
CFGS=${CFGS:-"flat_vz flat_vzA flat_vzR flat_vzAR"}; W_FIX=${W_FIX:-"0.1 0.2"}
B=MS_bgT1
for C in $CFGS; do
  if [ -f "$W/stage4/pred_${B}_t90_${C}_lgbmT1c_mean.csv" ]; then echo "   [$C] đã có, bỏ qua"; continue; fi
  step "[v6 $C] LightGBM 5 seed (CPU)"
  CFG=$C SAVE=ms_bgT1 BASE=$B OOF=MS_bg_oofall TAG=T1c ENGINES=lgbm bash "$REPO/scripts/experiments/exp_seeds.sh" 2>&1 | grep -a -E "^== |cv_gain|t51 val|Error|Traceback|engine|lgbm" || exit 1
done
SRCARG="v5=$B allR=${B}_t90_flat_allR_lgbmT1_mean"
for C in $CFGS; do SRCARG="$SRCARG ${C#flat_}=${B}_t90_${C}_lgbmT1c_mean"; done
for w in $W_FIX; do
  step "[val T160] w = $w cho mọi nguồn, bootstrap theo slide so với vz (không ngữ cảnh)"
  python -u "$SRC/experiments/t160_fuse.py" --src $SRCARG --w_fixed $w --ref vz --nboot 200 2>&1 | grep -a -v "^ *->"
done
echo "Đọc: ngữ cảnh có ích cho hệ thống tốt nhất nếu vzA / vzR / vzAR / allR hơn vz ở >= 80 % lần bootstrap, ở cả 2 giá trị w."
step "DONE t163"
