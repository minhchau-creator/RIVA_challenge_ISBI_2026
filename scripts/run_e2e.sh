#!/bin/bash
# T167 FULL — MỘT model đầu-cuối (UNI2-h + LoRA + head v5 + khối hiệu chỉnh học CHUNG) trên MỌI ảnh train → 1 file model → file nộp.
#   SMOKE=1 : chạy thử nhanh (vài ảnh, 20 bước), ghi ra tên riêng *_smoke để không đụng bản thật.
#   mặc định: khởi tạo từ v5 fold 0 (INIT=0), 1500 bước (bs 8 × accum 4), theo dõi val mỗi 300 bước, hợp nhất w = WF (0.1 = bản cuối).
#   Không ghi đè: checkpoint / file nộp / file model đã có thì dừng (đổi TAG, NAME) hoặc ghi file model ra tên mới có ngày giờ.
#   source ~/riva/activate.sh && cd ~/riva/code && bash scripts/run_e2e.sh 2>&1 | tee logs/stage3_e2e.log     (stage3_e2e_submit.sh gọi file này)
source "$(dirname "$0")/_common.sh"; set -o pipefail
SV=${SV:-ms_bgT1}; ENC=${ENC:-ms_bgT1}; INIT=${INIT:-0}; TAG=${TAG:-e2e_full}; NAME=${NAME:-E2E_T167_FULL}; STEPS=${STEPS:-1500}; SMOKE=${SMOKE:-0}
BASE=${BASE:-MS_bgT1}; WF=${WF:-0.1}; BUNDLE=${BUNDLE:-$W/t167_cervix_e2e_w01.pt}; TR_EXTRA=${TR_EXTRA:-}; PR_EXTRA=""; MD_EXTRA=""
if [ "$SMOKE" = 1 ]; then
  TAG="${TAG}_smoke"; NAME="${NAME}_SMOKE"; BUNDLE="$W/t167_cervix_e2e_smoke.pt"; rm -f "$BUNDLE"
  TR_EXTRA="--limit_images 4 --eval_every 10 --log_every 5 --workers 2 --overwrite $TR_EXTRA"; STEPS=20; PR_EXTRA="--limit_images 2 --overwrite"; MD_EXTRA="--limit 2"
fi
[ -e "$BUNDLE" ] && BUNDLE="${BUNDLE%.pt}_$(date +%Y%m%d_%H%M).pt"                   # file model đã có -> ghi ra tên mới
E2E="$SRC/stage3/train_end_to_end.py"; MODEL="$SRC/stage3/cervix_e2e_model.py"
f() { grep --line-buffered -a -v "^ *$"; }

step "[1/5] train đầu-cuối trên MỌI ảnh train: khởi tạo v5 fold $INIT | $STEPS bước | tag $TAG $TR_EXTRA"
python -u "$E2E" train --init_fold $INIT --save $SV --enc $ENC --base $BASE --tag $TAG --steps $STEPS --w $WF $TR_EXTRA 2>&1 | f || exit 1

step "[2/5] dự đoán val + final trên nút Co-DETR, hợp nhất w $WF -> FILE NỘP $RIVA3_OUT/${NAME}_w$WF/results_final.csv"
python -u "$E2E" predict --init_fold $INIT --save $SV --base $BASE --tag $TAG --members full_i$INIT --name $NAME --w $WF $PR_EXTRA 2>&1 | f || exit 1

if [ "$SMOKE" != 1 ] && [ -f "$W/stage4/pred_ADV_h_mrel_r_vk_ms_bgT1.csv" ]; then       # chỉ so được khi có sẵn dự đoán của bản học rời (nhánh ver9)
  step "[3/5] val bootstrap theo slide (200 lần): đầu-cuối so với học rời T160, cùng w $WF"
  python -u "$SRC/experiments/t160_fuse.py" --src t156h=ADV_h_mrel_r_vk_ms_bgT1 e2e=$NAME --w_fixed $WF --ref t156h --nboot 200 2>&1 | grep --line-buffered -a -v "^ *->"
fi

step "[4/5] xuất MỘT file model -> $BUNDLE"
python -u "$MODEL" export --save $SV --tag $TAG --members full_i$INIT --w $WF --out "$BUNDLE" 2>&1 | f || exit 1

step "[5/5] chạy file model từ ẢNH (Co-DETR -> ... -> dòng nộp): val (mAP) và final (so với file nộp bước 2)"
python -u "$MODEL" predict --bundle "$BUNDLE" --split val --tag ${NAME}_model_val $MD_EXTRA 2>&1 | f || exit 1
python -u "$MODEL" predict --bundle "$BUNDLE" --split final --tag ${NAME}_model_final --compare "$RIVA3_OUT/${NAME}_w$WF/results_final.csv" $MD_EXTRA 2>&1 | f || exit 1
step "DONE t167 full | nộp Kaggle: $RIVA3_OUT/${NAME}_w$WF/results_final.csv"
