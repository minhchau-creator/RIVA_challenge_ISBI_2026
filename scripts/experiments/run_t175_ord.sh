#!/bin/bash
# T175: loss "mức nặng" có ích không, và kết quả có phụ thuộc các mốc tự chọn không?  Train lại v5 cho FOLD (mặc định 0), cùng seed, cùng GPU.
#   ms_ord05 : như bản cuối (trọng số 0,5; mốc 0 / 0,05 / 0,25 / 0,60 / 0,85 / 0,90 / 0,95 / 1)
#   ms_ord0  : tắt loss mức nặng
#   ms_ordDeu: trọng số 0,5, mốc CÁCH ĐỀU 0, 1/6, ..., 1 (ENDO = NILM = 0): chỉ giữ thứ tự, không dùng số tự chọn
# Dùng: bash scripts/experiments/run_t175_ord.sh          (chạy lại được, biến thể xong rồi thì bỏ qua; FOLD=1 cho fold khác)
source "$(dirname "$0")/../_common.sh"; set -o pipefail; unset RIVA_FOLD_MAP
FOLD=${FOLD:-0}; T="$SRC/stage2/stage_2a_uni2h_lora/train_uni2h_lora.py"
python "$T" --help | grep -q -- "--ord_w" || { echo "LỖI: $T không có --ord_w"; exit 1; }
for v in "ms_ord05|0.5|cu" "ms_ord0|0|cu" "ms_ordDeu|0.5|deu"; do
  IFS='|' read -r NAME W_ORD ANCHOR <<< "$v"
  [ -f "$RIVA3_OUT/t62_mslora/${NAME}_folds${FOLD}_oof.csv" ] && { echo "== $NAME fold $FOLD đã xong, bỏ qua"; continue; }
  step "$NAME fold $FOLD (ord_w $W_ORD, mốc $ANCHOR)"
  python -u - "$T" "$ANCHOR" --save "$NAME" --folds "$FOLD" --ord_w "$W_ORD" ${EXTRA:-} << 'PY' || { echo "LỖI $NAME"; exit 1; }
import runpy, sys
import numpy as np
import config
script, anchor = sys.argv[1:3]
if anchor == "deu":
    m = dict(NILM=0, ENDO=0, INFL=1 / 6, ASCUS=2 / 6, LSIL=3 / 6, ASCH=4 / 6, HSIL=5 / 6, SCC=1)
    config.ORD_TARGET = np.array([m[c] for c in config.CLASSES], np.float32)
print("mốc mức nặng:", dict(zip(config.CLASSES, config.ORD_TARGET.round(2).tolist())), flush=True)
sys.argv = [script] + sys.argv[3:]
runpy.run_path(script, run_name="__main__")
PY
done
step "chấm"; python -u "$SRC/experiments/t175_ord_score.py" --ref ms_ord05 --runs ms_ord05 ms_ord0 ms_ordDeu
echo "=== DONE T175 $(date +%T)"
