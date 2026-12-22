#!/bin/bash
# T167 FULL — MỘT model đầu-cuối (UNI2-h + LoRA + head v5 + head thầy học CHUNG) trên MỌI ảnh train → 1 file model → file nộp.
#   SMOKE=1 : chạy thử nhanh (vài ảnh, 20 bước) để bắt lỗi trước.
#   mặc định: khởi tạo từ v5 fold 0 (INIT=0), 1500 bước (bs 8 × accum 4), theo dõi val mỗi 300 bước (chấm như T160, w = WF, mặc định 0.1 là bản cuối).
#   source ~/riva/activate.sh && cd ~/riva/code && nohup bash src/experiments/run_t167_full.sh > ~/riva/logs/t167_full.log 2>&1 &
source "$(dirname "$0")/../_common.sh"; set -o pipefail
# Cấu hình mặc định; đổi được bằng biến môi trường.
SV=${SV:-ms_bgT1}; ENC=${ENC:-ms_bgT1}; INIT=${INIT:-0}; TAG=${TAG:-e2e_full}; NAME=${NAME:-E2E_T167_FULL}; STEPS=${STEPS:-1500}; SMOKE=${SMOKE:-0}
BASE=${BASE:-MS_bgT1}; WF=${WF:-0.1}; BUNDLE=${BUNDLE:-$W/t167_cervix_e2e_w01.pt}; TR_EXTRA=${TR_EXTRA:-}; PR_EXTRA=""; MD_EXTRA=""
# Chạy thử: ít ảnh, ít bước, ghi ra tên riêng để không đè bản thật.
if [ "$SMOKE" = 1 ]; then
  TAG="${TAG}_smoke"; NAME="${NAME}_SMOKE"; BUNDLE="$W/t167_cervix_e2e_smoke.pt"
  TR_EXTRA="--limit_images 4 --eval_every 10 --log_every 5 --workers 2 $TR_EXTRA"; STEPS=20; PR_EXTRA="--limit_images 2"; MD_EXTRA="--limit 2"
fi
f() { grep --line-buffered -a -v "^ *$"; }

# BƯỚC 1. Train đầu cuối.
step "[1/5] train đầu-cuối trên MỌI ảnh train: khởi tạo v5 fold $INIT | $STEPS bước | tag $TAG $TR_EXTRA"
python -u "$SRC/stage2/t167_e2e_train.py" train --full --init_fold $INIT --save $SV --enc $ENC --base $BASE --tag $TAG --steps $STEPS --w $WF $TR_EXTRA 2>&1 | f || exit 1

# BƯỚC 2. Dự đoán và hợp nhất với Co-DETR (w = $WF).
step "[2/5] dự đoán val + final trên nút Co-DETR, hợp nhất T160 (w $WF) -> FILE NỘP $RIVA3_OUT/${NAME}_w$WF/results_final.csv"
python -u "$SRC/stage2/t167_e2e_train.py" predict --full --init_fold $INIT --save $SV --base $BASE --tag $TAG --members full_i$INIT --name $NAME --w $WF $PR_EXTRA 2>&1 | f || exit 1

# BƯỚC 3. So với bản học rời, bootstrap theo slide.
if [ "$SMOKE" != 1 ]; then
  step "[3/5] val bootstrap theo slide (200 lần): đầu-cuối (1 model) so với học rời T160 (v5 5 fold + head thầy 5 fold), cùng w $WF"
  python -u "$SRC/experiments/t160_fuse.py" --src t156h=ADV_h_mrel_r_vk_ms_bgT1 e2e=$NAME --w_fixed $WF --ref t156h --nboot 200 2>&1 | grep --line-buffered -a -v "^ *->"
fi

# BƯỚC 4. Đóng gói thành một file model.
step "[4/5] xuất MỘT file model -> $BUNDLE"
python -u "$SRC/stage2/t167_model.py" export --save $SV --tag $TAG --members full_i$INIT --w $WF --out "$BUNDLE" 2>&1 | f || exit 1

# BƯỚC 5. Chạy file model từ ảnh để kiểm tra lại.
step "[5/5] chạy file model từ ẢNH (Co-DETR -> ... -> dòng nộp): val (mAP) và final (so với file nộp bước 2)"
python -u "$SRC/stage2/t167_model.py" predict --bundle "$BUNDLE" --split val --tag ${NAME}_model_val $MD_EXTRA 2>&1 | f || exit 1
python -u "$SRC/stage2/t167_model.py" predict --bundle "$BUNDLE" --split final --tag ${NAME}_model_final --compare "$RIVA3_OUT/${NAME}_w$WF/results_final.csv" $MD_EXTRA 2>&1 | f || exit 1
step "DONE t167 full | nộp Kaggle: $RIVA3_OUT/${NAME}_w$WF/results_final.csv (hoặc $RIVA3_OUT/${NAME}_model_final/results_final.csv nếu so khớp tốt)"
