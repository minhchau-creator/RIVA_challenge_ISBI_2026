#!/bin/bash
# T172: dụng cụ nào giúp tầng 2 phân loại tốt hơn? (không train lại UNI2-h, ít VRAM)   SMOKE=1: thử nhanh
#   source ~/riva/activate.sh && cd ~/riva/code && bash scripts/experiments/run_t172.sh 2>&1 | tee logs/t172.log
source "$(dirname "$0")/../_common.sh"; set -o pipefail
# SMOKE=1: chỉ chạy rất ít để thử.
A=""; [ "${SMOKE:-0}" = 1 ] && A="--seeds 1 --epochs 1 --nboot 100 --only them_tier66 bo_tier66 chi_tier66 them_gia"
step "T172 $A"; python -u "$SRC/experiments/t172_branch_cls.py" $A ${EXTRA:-} || { echo "LỖI t172"; exit 1; }
echo "=== DONE run_t172 $(date +%T)"
