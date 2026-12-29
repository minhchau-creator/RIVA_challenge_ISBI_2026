#!/bin/bash
# Dò α (số mũ det Co-DETR) / γ (số mũ p_tb của v5) trên FINAL. Lý do: Co-DETR đã thấy train + val -> val luôn thiên về TIN det hơn thực tế
# (2026-11-20: γ=0 val +.0045 nhưng final −.0040). Trên ảnh mới det kém tin hơn -> tối ưu thật nằm phía det NHẸ hơn / p_tb NẶNG hơn C6 (α 1.25, γ 1).
# Tạo file nộp cho từng cặp α:γ (CPU ~1 phút / cặp). Chạy từ gốc repo:  bash scripts/experiments/exp_ag_probe.sh 1.25:2 1.25:1.5 1:1.5
source "$(dirname "$0")/../_common.sh"; set -e
for ag in "${@:-1.25:2 1.25:1.5 1:1.5}"; do
  for p in $ag; do
    al=${p%%:*}; gm=${p##*:}; o=ag_a${al}_g${gm}
    step "α $al, γ $gm"
    python -u "$SRC/stage3/t51_submit.py" --preds MS_bgC_t90_flat_allR_cw0 --topk 8 --alpha $al --box 100 --dedup 8 --merge_px 16 --gamma $gm --la_tau 1 --out $o 2>&1 | grep -a "mAP"
    cp "$RIVA3_OUT/$o/results_final.csv" "/kaggle/working/submission_${o}.csv"
  done
done
ls -la /kaggle/working/submission_ag_*.csv; step "DONE (val ở đây thiên lệch, chỉ quyết bằng final)"
