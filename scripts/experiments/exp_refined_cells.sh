#!/bin/bash
# Ghép điểm tinh chỉnh của bạn (MeanHead + Tier66) vào pipeline 0.18623 rồi tạo 4 file nộp. CPU ~5 phút. Chạy từ gốc repo:
#   REFINED=/kaggle/input/<dataset>/cells_codetr_refined.csv bash scripts/experiments/exp_refined_cells.sh
# Val bị thổi phồng (Co-DETR đã thấy val) -> chỉ xem cho biết; quyết định bằng FINAL.
source "$(dirname "$0")/../_common.sh"; set -e -o pipefail
REFINED=${REFINED:?đặt REFINED=đường dẫn cells_codetr_refined.csv}
python -u "$SRC/experiments/exp_refined_cells.py" --refined "$REFINED"
for v in "" _rs _rp _rsp _rgp; do
  python -u "$SRC/stage3/t51_submit.py" --preds MS_bgC_t90_flat_allR_cw0$v --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out ref$v 2>&1 | grep --line-buffered -a "mAP [0-9]" | sed "s/^/[${v:-gốc}] /"
  [ -n "$v" ] && cp "$RIVA3_OUT/ref$v/results_final.csv" "/kaggle/working/submission_ref$v.csv"
done
ls -la /kaggle/working/submission_ref_*.csv; echo "=== DONE (mốc: final 0.18623)"
