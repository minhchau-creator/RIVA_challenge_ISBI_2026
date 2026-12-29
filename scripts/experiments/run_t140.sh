#!/bin/bash
# T140 · thử nhanh loss ORCU (CPU, ~vài chục phút): head MLP trên z của v5 (t76 dump) — ce / nbr / sord / orcu, 3 seed, OOF 5 fold + val.
#   nohup bash scripts/experiments/run_t140.sh > logs/t140.log 2>&1 &        (SAVE=<thư mục t76> nếu không phải ms_bgC)
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"; source "$REPO/configs/riva_env.sh" 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "${RIVA_CONDA_ENV:-riva}"
export PYTHONPATH="$SRC:$SRC/stage2${PYTHONPATH:+:$PYTHONPATH}"; W=${RIVA3_WORK:?thiếu RIVA3_WORK}
echo "== bản t76 có z: $(ls -d "$W"/t76/*/ 2>/dev/null | while read d; do [ -f "$d/z_train.npy" ] && basename "$d"; done | tr '\n' ' ')   $(date +%H:%M)"
python -u "$SRC/stage2/orcu_loss.py" || exit 1
python -u "$SRC/experiments/t140_orcu_head.py" --save "${SAVE:-ms_bgC}" --seeds "${SEEDS:-3}" --threads "${THREADS:-8}" --write || exit 1
echo "=== DONE run_t140 $(date +%H:%M)"
