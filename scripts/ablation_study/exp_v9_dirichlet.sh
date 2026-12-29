#!/bin/bash
# v9_dirichlet — thử 3 cách kết hợp Dirichlet với head cây HGB (CPU; chạy được trên bio-lab hoặc medbel).
#   ① HGB -> Dirichlet calibration (hậu xử lý):   an_dircal.py trên OOF v6 (temp / vector / dir / dir_ord theo thang Bethesda)
#   ② đặc trưng kiểu Dirichlet VÀO HGB:            t90 --cfg flat_allRU (nhóm U = độ mâu thuẫn bộ 3 + entropy + vị trí trên thang)
#   ③ cây xuất EVIDENCE, loss Dirichlet (EDL):     t90 --engine edl (XGBoost objective tự viết, p = α / Σα)
# Mỗi cách: CV 5 fold OOF train + val mAP (t90) + t51 tham số bản nộp -> results_final.csv để nộp.
# Chạy từ repo (sau khi kích hoạt env + source môi trường):  bash scripts/ablation_study/exp_v9_dirichlet.sh 2>&1 | tee logs/v9_dirichlet.log
# STEPS="0 1 2 3" mặc định (0 = tạo OOF v6 nếu chưa có). SAVE / BASE đổi khi dùng bộ v5 khác (vd SupCon: SAVE=ms_bgSSC BASE=MS_bgSSC OOF=MS_bgSS_oofall).
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"
export PYTHONPATH="$SRC:$SRC/stages:$SRC/codetr:$SRC/ablation_study${PYTHONPATH:+:$PYTHONPATH}"
SAVE=${SAVE:-ms_bgC}; BASE=${BASE:-MS_bgC}; OOF=${OOF:-MS_bg_oofall}; STEPS=${STEPS:-"0 1 2 3"}
W=$(python -c "from config import WORK; print(WORK)"); T90="python -u $SRC/ablation_study/t90_group_tree.py --save $SAVE --oof $OOF --base $BASE --base_fold ${BASE}_f{f}"
T51="--topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"
FILT='grep --line-buffered -a -v -i warn'
t51() { echo "   -- t51 $1"; python -u "$SRC/t51_submit.py" --preds "$1" $T51 --out "v9_$1" 2>&1 | grep -a -E "mAP [0-9]|final:|^->|Error"; }

echo "== kiểm tra đầu vào (WORK=$W)"
miss=0
for f in "t76/$SAVE/keepers.csv" "t76/$SAVE/members.csv" "t76/$SAVE/z_train.npy" "t76/$SAVE/z_eval_f0.npy" "stage4/pred_${OOF}.csv" "stage4/pred_${BASE}.csv" "stage4/pred_${BASE}_f0.csv"; do
  if [ -e "$W/$f" ]; then echo "   ok  $f"; else echo "   THIẾU $f"; miss=1; fi
done
[ $miss = 1 ] && { echo "!! thiếu đầu vào t90 -> dừng (gửi danh sách THIẾU)"; exit 1; }
python -c "import xgboost" 2>/dev/null || { echo "== cài xgboost (cho ③)"; pip install -q xgboost || exit 1; }

if [[ " $STEPS " == *" 0 "* ]]; then
  echo "== [0] t90 flat_allR (HGB gốc v6) + OOF + pred   $(date +%H:%M)"
  $T90 --cfg flat_allR --suffix _an --save_oof 2>&1 | $FILT | grep -a -E "^v5:|CV fold|== |->|Error|Traceback"
fi
if [[ " $STEPS " == *" 1 "* ]]; then
  echo "== [1] Dirichlet calibration trên OOF (thay / chồng lên HGB)   $(date +%H:%M)"
  python -u "$SRC/ablation_study/an_dircal.py" 2>&1 | $FILT
  for p in ${BASE}_cal_dir ${BASE}_cal_dir_ord ${BASE}_t90_flat_allR_cw0 ${BASE}_t90_flat_allR_cw0_cal_vector ${BASE}_t90_flat_allR_cw0_cal_dir ${BASE}_t90_flat_allR_cw0_cal_dir_ord; do
    [ -e "$W/stage4/pred_$p.csv" ] && t51 "$p" || echo "   (bỏ $p: chưa có pred)"
  done
fi
if [[ " $STEPS " == *" 2 "* ]]; then
  echo "== [2] HGB + nhóm U (độ mâu thuẫn kiểu Dirichlet)   $(date +%H:%M)"
  $T90 --cfg flat_allRU --suffix _v9u --save_oof --write 2>&1 | $FILT | grep -a -E "^v5:|CV fold|== |->|Error|Traceback"
  t51 "${BASE}_t90_flat_allRU_v9u"
fi
if [[ " $STEPS " == *" 3 "* ]]; then
  for c in flat_allR flat_allRU; do
    echo "== [3] cây EVIDENCE (EDL, Dirichlet) cfg $c   $(date +%H:%M)"
    $T90 --cfg $c --engine edl --suffix _v9edl --save_oof --write 2>&1 | $FILT | grep -a -E "^v5:|CV fold|== |->|Error|Traceback"
    t51 "${BASE}_t90_${c}_v9edl"
  done
fi
echo "== xong $(date +%H:%M). File nộp: <RIVA3_OUT>/v9_<tên pred>/results_final.csv"
echo "=== DONE"
