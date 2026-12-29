#!/bin/bash
# Gộp điểm det Co-DETR kiểu khác -> file nộp cho từng biến thể (CPU ~5 phút). Chạy từ gốc repo:  bash scripts/experiments/exp_det_agg.sh
# Val bị thổi phồng (Co-DETR đã thấy val) -> chỉ để kiểm tra không hỏng; QUYẾT ĐỊNH bằng điểm Kaggle final.
source "$(dirname "$0")/../_common.sh"; set -e
step "1/2 tính det mới"; python -u "$SRC/experiments/exp_det_agg.py"
for v in max nor nor3 geo; do
  step "2/2 t51 hậu xử lý v6 với det = $v"
  python -u "$SRC/stage3/t51_submit.py" --preds MS_bgC_t90_flat_allR_cw0_det$v --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out det_$v 2>&1 | grep -a "mAP"
  cp "$RIVA3_OUT/det_$v/results_final.csv" "/kaggle/working/submission_det_$v.csv" 2>/dev/null || cp "$RIVA3_OUT/det_$v/results_final.csv" "$REPO/submission_det_$v.csv"
done
ls -la /kaggle/working/submission_det_*.csv 2>/dev/null || ls -la "$REPO"/submission_det_*.csv
step "DONE (det_max phải ra val .2606 và file giống submission_best.csv)"
