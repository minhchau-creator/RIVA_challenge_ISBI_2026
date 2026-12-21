#!/bin/bash
# STAGE 3 · HẬU XỬ LÝ -> FILE NỘP (Kaggle RIVA Track A, mAP50-95, box cố định 100 px).
#   chỉnh logit τ = 1 (log p'(c) = log p(c) + log tần suất lớp train) -> gộp trùng 16 px (trộn xác suất theo det)
#   -> conf(c) = det^1.25 · p(c) · p_tb (γ = 1) -> top-8 lớp / tế bào -> bỏ trùng cùng lớp 8 px -> box 100 × 100, tối đa 100 dòng / lớp / ảnh.
# CPU ~1 phút. Ra: $RIVA3_OUT/best_v6/results_final.csv (+ bản sao submission_best.csv ở gốc repo). In mAP val (lưu ý: Co-DETR đã thấy val khi train).
# Chạy từ gốc repo:  bash src/stage3/stage3_postprocess.sh
# DETECTOR=own: bản tự làm hoàn toàn -> hậu xử lý v8 (gộp 20 px, α ENDO/INFL .5, LSIL/NILM .75, γ HSIL/ASCH 2.5) -> final 0.17762.
source "$(dirname "$0")/../_common.sh"; set -e; DETECTOR=${DETECTOR:-codetr}
# Nhánh detector tự train (bản v8 cũ).
if [ "$DETECTOR" = own ]; then
  step "3.1 t51 (hậu xử lý v8, detector tự train)"
  python -u "$SRC/stage3/t51_submit.py" --preds MS_bg_t90_flat_allR_cw0 --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 20 --gamma 1 --la_tau 1 \
    --alpha_cls ENDO:0.5 INFL:0.5 LSIL:0.75 NILM:0.75 --gamma_cls HSIL ASCH --gamma_c 2.5 --out best_v8_own
  cp "$RIVA3_OUT/best_v8_own/results_final.csv" "$REPO/submission_own_v8.csv"; step "DONE STAGE 3 -> $REPO/submission_own_v8.csv"
# Nhánh dùng Co-DETR (bản v6). Bản cuối T167 tự xuất file nộp, không qua script này.
else
  step "3.1 t51 (hậu xử lý v6)"
  python -u "$SRC/stage3/t51_submit.py" --preds MS_bgC_t90_flat_allR_cw0 --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out best_v6
  cp "$RIVA3_OUT/best_v6/results_final.csv" "$REPO/submission_best.csv"; step "DONE STAGE 3 -> $REPO/submission_best.csv"
fi
