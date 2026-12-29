#!/bin/bash
# T139 · DÒ cấu hình vừa 11 GB cho Co-DETR ViT-L tự train: thử lần lượt từ LỆCH GỐC ÍT NHẤT, mỗi cấu hình chạy thử ~5 phút (PART=smoke).
# ĐẠT = >= 3 dòng Epoch (30 bước), không bước nào bị bỏ vì hết GPU, bộ nhớ đỉnh <= PEAK_MAX MiB (chừa dư cho ảnh đông tế bào).
# Dừng ở cấu hình đạt đầu tiên, in dòng 'memory' / 'time', ước lượng thời gian 12 epoch và lệnh train đầy đủ.
#   nohup bash scripts/experiments/run_top1_probe.sh > logs/top1_probe.log 2>&1 &
# Luôn: fp16 + bỏ nhánh mask + batch 1 x cộng dồn 2. Ảnh 1024 hết bộ nhớ kể cả đóng băng cả backbone (probe 07/12) -> bắt đầu từ 768.
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"; R=${RETRAIN_DIR:-$HOME/riva/top1_retrain}; PEAK_MAX=${PEAK_MAX:-8800}
for cfg in "IMG=768 FREEZE=12" "IMG=768 FREEZE=12 NO_EMA=1" "IMG=768 FREEZE=24 NO_EMA=1" "IMG=640 FREEZE=24 NO_EMA=1"; do
  echo; echo "######## thử: $cfg   $(date +%H:%M:%S)"
  rm -rf "$R/smoke"
  env $cfg PART=smoke SMOKE_SEC=${PROBE_SEC:-300} bash "$REPO/scripts/experiments/run_top1_retrain.sh" 2>&1 | grep -aE "Epoch \[|out of memory|Error|config OK|config phẳng" | cut -c1-230
  L="$R/smoke_raw.log"
  n=$(grep -ac "Epoch \[1\]\[" "$L" 2>/dev/null); sk=$(grep -ac "bỏ qua bước" "$L" 2>/dev/null); oom=$(grep -ac "CUDA out of memory" "$L" 2>/dev/null)
  peak=$(grep -aoE "memory: [0-9]+" "$L" 2>/dev/null | awk '{if ($2 > m) m = $2} END {print m + 0}')
  t=$(grep -a "Epoch \[1\]\[" "$L" 2>/dev/null | tail -3 | grep -aoE "[^_]time: [0-9.]+" | awk '{s += $NF; k++} END {if (k) printf "%.2f", s / k}')
  echo "   -> $cfg: ${n:-0} dòng Epoch | bỏ bước ${sk:-0} | OOM chết ${oom:-0} | bộ nhớ đỉnh ${peak} MiB | ${t:-?} s/bước"
  if [ "${n:-0}" -ge 3 ] && [ "${sk:-0}" = 0 ] && [ "${oom:-0}" = 0 ] && [ "${peak:-99999}" -le "$PEAK_MAX" ]; then
    echo; echo "=== VỪA: $cfg  (bộ nhớ đỉnh $peak MiB, $t s/bước -> 12 epoch x 828 bước ≈ $(awk -v t="$t" 'BEGIN {printf "%.1f", 12 * 828 * t / 3600}') giờ, chưa tính đánh giá val)"
    echo "Lệnh train đầy đủ (dán nguyên, vẫn tự đợi GPU):"
    echo "  nohup bash -c 'while [ \$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt 10000 ]; do sleep 5; done; $cfg PART=full bash scripts/experiments/run_top1_retrain.sh' > logs/top1_retrain.log 2>&1 &"
    echo "=== DONE probe $(date +%H:%M)"; exit 0
  fi
done
echo; echo "!! không cấu hình nào đạt -> gửi log này để chỉnh (số query / DN / head phụ)"; echo "=== DONE probe $(date +%H:%M)"
