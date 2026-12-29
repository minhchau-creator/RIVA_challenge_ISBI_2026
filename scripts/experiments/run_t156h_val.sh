#!/bin/bash
# T156h -> VAL + FILE NỘP FINAL cho 2 cấu hình qua cổng CV (r_vk 96 % mốc v6, mrel_r_vk 91 % — bản đủ khối của thầy).
#   head chỉ đổi p(c | tb) (plab giữ v5) -> nộp theo đúng 2 đường hậu xử lý của v6:
#     A = head + maxnorm                 (KHÔNG LightGBM ở bất kỳ đâu)
#     B = head + T134 objg + maxnorm     (T134 = objectness ý tưởng Kong, bên trong là LightGBM -> chỉ để so với 0.20663)
#   Mốc cùng cách tính: v6 LightGBM A / B (B = bản đã nộp 0.20663).
#   nohup bash scripts/experiments/run_t156h_val.sh > logs/t156h_val.log 2>&1 &
source "$(dirname "$0")/../_common.sh"; set -o pipefail
SV=${SV:-ms_bgT1}; TAGS=${TAGS:-"r_vk mrel_r_vk"}
C="--topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"
V6=MS_bgT1_t90_flat_allR_lgbmT1_mean
for T in $TAGS; do
  N=ADV_h_${T}_$SV
  [ -f "$W/t76/$SV/adv_h_$T/fold0.pt" ] || { echo "!! thiếu $W/t76/$SV/adv_h_$T/fold0.pt"; exit 1; }
  step "[$T] predict nút top1 val/test (TB 5 head fold)"
  python -u "$SRC/stage2/t156_advisor.py" predict --save $SV --tag adv_h_$T --name $N 2>&1 | grep -a -E "fold [0-9]:|cập nhật|Error|Traceback" || exit 1
  echo "--- [$T] conf cũ (t51, như v5 / v6 trước T149)"
  python -u "$SRC/stage3/t51_submit.py" --preds $N $C --out t156h_${T}_old 2>&1 | grep -a -E "mAP [0-9]|Error|Traceback" | sed 's/^/   /'
  echo "--- [$T] A = head + maxnorm"
  V6_PRED=$N T150_PREFIX=t156h_$T python -u "$SRC/experiments/t149_v6_conf.py" --write v6:maxnorm:1.25:1:1:8 2>&1 | grep -a -E "^->|Error|Traceback" | sed 's/^/   /'
  step "[$T] T134 objectness trên head (CPU, ~10–20 phút)"
  python -u "$SRC/stage3/t134_objectness.py" --pred $N --tier66 2>&1 | grep -a -E "^->|AP|AUC|Error|Traceback" | tail -6
  echo "--- [$T] B = head + T134 objg + maxnorm (cấu hình đã nộp 0.20663)"
  V6_PRED=$N T150_PREFIX=t156h_$T python -u "$SRC/experiments/t149_v6_conf.py" --write v6objg:maxnorm:1.25:0.5:1:8 2>&1 | grep -a -E "^->|Error|Traceback" | sed 's/^/   /'
done
step "[mốc] v6 LightGBM, cùng cách tính"
V6_PRED=$V6 T150_PREFIX=t156h_ref python -u "$SRC/experiments/t149_v6_conf.py" --write v6:maxnorm:1.25:1:1:8 v6objg:maxnorm:1.25:0.5:1:8 2>&1 | grep -a -E "^->|Error|Traceback" | sed 's/^/   /'
step "[file nộp final]"
ls -1 "$RIVA3_OUT"/t156h_*/results_final.csv 2>/dev/null | sed 's/^/   /'
step "DONE t156h_val"
