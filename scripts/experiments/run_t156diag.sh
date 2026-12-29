#!/bin/bash
# T156 chẩn đoán: head của thầy đổi CẢ lớp p(c|tb) lẫn plab (thứ hạng tế bào/nền); v6 LightGBM chỉ đổi lớp.
#   _cls = chỉ đổi lớp (plab giữ v5, như v6) | _obj = chỉ đổi plab (lớp giữ v5). Dùng checkpoint có sẵn, không train lại.
#   bash scripts/experiments/run_t156diag.sh 2>&1 | tee logs/t156diag.log
source "$(dirname "$0")/../_common.sh"; set -o pipefail
SV=${SV:-ms_bgT1}; TAGS=${TAGS:-"concate xattne concatb xattnb"}
for T in $TAGS; do
  N=ADV_${T}_$SV
  [ -f "$W/t76/$SV/adv_$T/fold0.pt" ] || { echo "!! bỏ qua $T: thiếu $W/t76/$SV/adv_$T/fold0.pt"; continue; }
  step "[predict] $T (đủ / _cls / _obj)"
  python -u "$SRC/stage2/t156_advisor.py" predict --save $SV --tag adv_$T --name $N --variants 2>&1 | grep -a -E "cập nhật|Error|Traceback" || exit 1
  for V in "" _cls _obj; do
    echo "--- $T${V:-_đủ}"
    python -u "$SRC/stage3/t51_submit.py" --preds $N$V --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out t156diag_$T${V}_old 2>&1 | grep -a -E "mAP [0-9]|Error|Traceback" | sed 's/^/   conf cũ: /'
    V6_PRED=$N$V T150_PREFIX=t156diag_$T$V python -u "$SRC/experiments/t149_v6_conf.py" --write v6:maxnorm:1.25:1:1:8 2>&1 | grep -a -E "^->|Error|Traceback" | sed 's/^/   /'
  done
done
step "DONE t156diag"
