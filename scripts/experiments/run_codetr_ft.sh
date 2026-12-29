#!/bin/bash
# T141 · FINE-TUNE Co-DETR ViT-L từ checkpoint đội hạng 1 (jht010312, RIVA_Track_A_codetr_instance.pth) ở ẢNH GỐC 1024 px trên GPU 11 GB:
# đóng băng backbone + neck + encoder (chỉ chạy forward, không lưu activation -> vừa bộ nhớ), chỉ học decoder + head phân lớp / box + head phụ.
# Mục đích: NỀN để thử cải tiến phân loại / xếp hạng (loss thứ bậc, lớp hiếm, objectness...) — so baseline fine-tune với bản cải tiến, CÙNG điều kiện.
#   PART=probe bash scripts/experiments/run_codetr_ft.sh                         (~5 phút / mức: dò mức đóng băng vừa 11 GB, in bộ nhớ đỉnh + s/bước)
#   PART=full  nohup bash scripts/experiments/run_codetr_ft.sh > logs/ft_base.log 2>&1 &
#   PART=infer bash scripts/experiments/run_codetr_ft.sh                         (checkpoint tốt nhất -> <WORK>/ft_base_raw.csv + mAP val so với top1 gốc)
# Biến: TAG (tên thí nghiệm, mặc định ft_base), LEVEL (1 | 2, mức đóng băng), EPOCHS (4), LR (1e-5), CUM (2), NO_EMA (1).
#   LEVEL 1: backbone, neck, encoder (+ level_embeds)       LEVEL 2: + head phụ (rpn_head, roi_head, bbox_head) cũng đóng băng
# Cải tiến (giữ nguyên mọi thứ khác, chỉ đổi TAG):
#   T142 TAG=ft_sord CLS_LOSS=sord SORD_TAU=0.5  -> head DINO học mục tiêu mềm theo thang Bethesda (patch 7 trong run_top1_retrain.sh)
#   T143 TAG=ft_orcu CLS_LOSS=orcu SORD_TAU=0.5 LBE_W=1.0 LBE_S=3.0 -> + log-barrier một đỉnh (ORCU đầy đủ)
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"; PART=${PART:-probe}
TOP1=${TOP1_CKPT:-$HOME/riva/top1/RIVA_Track_A_codetr_instance.pth}
L1="backbone,neck,query_head.transformer.encoder,query_head.transformer.level_embeds"; L2="$L1,rpn_head,roi_head,bbox_head"
run() {   # $1 = LEVEL, $2 = PART của run_top1_retrain
  local fm=$L1; [ "$1" = 2 ] && fm=$L2
  env INIT="$TOP1" TAG="${TAG:-ft_base}" OUT="${TAG:-ft_base}_raw.csv" RETRAIN_DIR="$HOME/riva/codetr_ft/${TAG:-ft_base}" \
      MIN_FREE=${MIN_FREE:-8500} IMG=1024 FREEZE=0 MASK=0 NO_EMA=${NO_EMA:-1} EPOCHS=${EPOCHS:-4} LR=${LR:-1e-5} WARM=${WARM:-100} CUM=${CUM:-2} FREEZE_MODS="$fm" \
      PART=$2 SMOKE_SEC=${PROBE_SEC:-300} bash "$REPO/scripts/experiments/run_top1_retrain.sh"
}
[ -f "$TOP1" ] || { echo "!! không thấy $TOP1"; exit 1; }
if [ "$PART" = probe ]; then
  for lv in 1 2; do
    echo; echo "######## mức đóng băng $lv   $(date +%H:%M:%S)"
    run $lv smoke 2>&1 | grep -aE "Epoch \[|out of memory|Error|config OK|fine-tune|bỏ qua bước" | cut -c1-230
    L="$HOME/riva/codetr_ft/${TAG:-ft_base}/smoke_raw.log"
    n=$(grep -ac "Epoch \[1\]\[" "$L"); sk=$(grep -ac "bỏ qua bước" "$L"); oom=$(grep -ac "CUDA out of memory" "$L")
    peak=$(grep -aoE "memory: [0-9]+" "$L" | awk '{if ($2 > m) m = $2} END {print m + 0}')
    t=$(grep -a "Epoch \[1\]\[" "$L" | tail -3 | grep -aoE "[^_]time: [0-9.]+" | awk '{s += $NF; k++} END {if (k) printf "%.2f", s / k}')
    echo "   -> mức $lv: ${n:-0} dòng Epoch | bỏ bước $sk | OOM chết $oom | bộ nhớ đỉnh $peak MiB | ${t:-?} s/bước"
    if [ "${n:-0}" -ge 3 ] && [ "$sk" = 0 ] && [ "$oom" = 0 ] && [ "$peak" -le "${PEAK_MAX:-9000}" ]; then
      echo; echo "=== VỪA: LEVEL=$lv (đỉnh $peak MiB, $t s/bước -> ${EPOCHS:-4} epoch x 828 bước ≈ $(awk -v t="$t" -v e="${EPOCHS:-4}" 'BEGIN {printf "%.1f", e * 828 * t / 3600}') giờ + đánh giá val)"
      echo "Lệnh fine-tune baseline (dán nguyên, tự đợi GPU):"
      echo "  nohup bash -c 'while [ \$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt 8500 ]; do sleep 5; done; LEVEL=$lv PART=full bash scripts/experiments/run_codetr_ft.sh' > logs/ft_base.log 2>&1 &"
      echo "=== DONE probe $(date +%H:%M)"; exit 0
    fi
  done
  echo "!! cả 2 mức đều không vừa -> gửi log"; echo "=== DONE probe $(date +%H:%M)"
else
  run "${LEVEL:-1}" "$PART"
fi
