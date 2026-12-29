#!/bin/bash
# THỬ NGHIỆM #2 · sửa lệch train/test của head cây v6 (CPU ~15–30 phút, KHÔNG cần GPU / UNI2-h).
# Head v6 học trên nút RT-DETR của ảnh train (~150 nút / ảnh) nhưng dự đoán trên nút Co-DETR (~93 nút / ảnh). Nhóm R (z, log p trừ MẶT BẰNG ẢNH)
# và A[:, 4] (số NÚT trong 100 px) phụ thuộc tập nút của ảnh -> lệch phân bố. Bản sửa: khi dự đoán val / test, mặt bằng ảnh và số nút lân cận
# lấy từ tập nút RT-DETR của CHÍNH ảnh đó (t76/ms_bg, như lúc train); tế bào cần phân loại vẫn là nút Co-DETR.
# Ra: submission_ctxR.csv ở gốc repo (đánh giá bằng điểm Kaggle FINAL; mAP val in ra bị thổi phồng vì Co-DETR đã thấy val).
# Chạy từ gốc repo:  bash scripts/ablation_study/exp2b_ctx.sh
source "$(dirname "$0")/../_common.sh"; set -e
step "1/2 v6 (t90 flat_allR) với ngữ cảnh ảnh từ nút RT-DETR -> pred_MS_bgC_t90_flat_allR_cw0_ctxR"
python -u "$SRC/ablation_study/t90_group_tree.py" --save ms_bgC --oof MS_bg_oofall --base MS_bgC --base_fold "MS_bgC_f{f}" --cfg flat_allR --suffix _cw0_ctxR --write \
  --ctx_save ms_bg --ctx_base_fold "MS_bg_f{f}" 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a --line-buffered -E "#2|^==|^v5:|Error|Traceback"
step "2/2 hậu xử lý v6 -> submission_ctxR.csv (so với bản nộp 0.18623: cùng mọi thứ, chỉ khác ngữ cảnh ảnh)"
python -u "$SRC/t51_submit.py" --preds MS_bgC_t90_flat_allR_cw0_ctxR --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out exp_ctxR 2>&1 | grep -a -E "mAP [0-9]|final:"
cp "$RIVA3_OUT/exp_ctxR/results_final.csv" "$REPO/submission_ctxR.csv"
step "DONE #2 -> $REPO/submission_ctxR.csv"
