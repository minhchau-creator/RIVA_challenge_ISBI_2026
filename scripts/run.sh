#!/bin/bash
# BEST · final 0.19864: detector Co-DETR ViT-L của đội hạng 1 (jht010312, chỉ lấy VỊ TRÍ + điểm det) -> phân loại CỦA MÌNH v5 -> v6 LightGBM 5 seed
#        -> T134 chấm lại điểm det kiểu Tier66 (ý tưởng của đội Yan Kong, học trên val sạch) -> t51 objg (det := √(det·s), α 1.25, γ 0.5).
# Chạy:  bash scripts/run.sh > logs/best_top1.log 2>&1 &      (bước đã có kết quả thì tự bỏ qua)
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; V="$REPO/src"; cd "$REPO"
[ -f configs/riva_env.sh ] && source configs/riva_env.sh     # tuỳ chọn: đường dẫn riêng của máy
export RIVA3_WORK=${RIVA3_WORK:-$REPO/work} RIVA3_OUT=${RIVA3_OUT:-$REPO/outputs}
export RIVA_UNI2_DIR=${RIVA_UNI2_DIR:-$REPO/checkpoints/uni2-h} RIVA_METRICS_DIR=${RIVA_METRICS_DIR:-$REPO/riva_metrics}
export RIVA_IMG_DIR=${RIVA_IMG_DIR:-$REPO/data/riva_preliminar/images} RIVA_ANN_DIR=${RIVA_ANN_DIR:-$REPO/data/riva_preliminar/annotations}
export RIVA_FINAL_IMG_DIR=${RIVA_FINAL_IMG_DIR:-$REPO/data/riva_final_evaluation/test} RIVA_MASK_DIR=${RIVA_MASK_DIR:-$REPO/data/preprocessed_data/RIVA_mask}
export TOP1_CKPT=${TOP1_CKPT:-$REPO/checkpoints/RIVA_Track_A_codetr_instance.pth} HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONPATH="$V:$V/stage0:$V/stage1:$V/stage1/rt-detr:$V/stage1/co-detr:$V/stage2:$V/stage3${PYTHONPATH:+:$PYTHONPATH}"
export CODETR_HOME=${CODETR_HOME:-$HOME/riva/codetr} RIVA_CONDA_ENV=${RIVA_CONDA_ENV:-riva} CODETR_CONDA_ENV=${CODETR_CONDA_ENV:-codetr}
# các stage*.sh của bản phát hành đọc riva_env.sh -> tự ghi từ các biến ở trên nếu chưa có (chỉ đường dẫn, không có bí mật)
[ -f "$REPO/configs/riva_env.sh" ] || for k in RIVA_IMG_DIR RIVA_ANN_DIR RIVA_FINAL_IMG_DIR RIVA3_WORK RIVA3_OUT RIVA_MASK_DIR RIVA_UNI2_DIR RIVA_METRICS_DIR CODETR_HOME TOP1_CKPT RIVA_CONDA_ENV CODETR_CONDA_ENV; do
  echo "export $k=${!k}"; done > "$REPO/configs/riva_env.sh"
mkdir -p "$RIVA3_WORK" "$RIVA3_OUT"; W=$RIVA3_WORK
step() { echo; echo "=== $* $(date +%T)"; }

step "0 chuẩn bị (mask CellposeSAM, nuclei.csv, label_bias.json)";  bash "$REPO/scripts/stage0_prepare.sh"
step "1A RT-DETR tự train -> nodes.csv (nút TRAIN để học v5 / v6)";    [ -f "$W/nodes.csv" ] || python -u "$V/stage1/stage1_detect.py" --part A
step "2 v5 5 fold + OOF train (giống bản Co-DETR)";                 [ -f "$W/stage4/pred_MS_bg_oofall.csv" ] || DETECTOR=own bash "$REPO/scripts/stage2_classify.sh"
step "1B detector đội hạng 1 (cần env codetr + CODETR_HOME, xem stage1/README.md) -> nodes_top1.csv"
[ -f "$W/nodes_top1.csv" ] || bash "$REPO/scripts/experiments/run_top1_det.sh"
# run_top1_cls.sh chép đặc trưng nút train từ t76/ms_bgC; nút train của ms_bg giống hệt nên trỏ sang đó nếu chưa có
[ -e "$W/t76/ms_bgC" ] || [ ! -d "$W/t76/ms_bg" ] || ln -sfn ms_bg "$W/t76/ms_bgC"
step "2' v5 -> v6 LightGBM 5 seed trên nút top1 -> stage4/pred_MS_bgT1_t90_flat_allR_lgbmT1_mean.csv (final 0.19125)"
[ -f "$W/stage4/pred_MS_bgT1_t90_flat_allR_lgbmT1_mean.csv" ] || bash "$REPO/scripts/experiments/run_top1_cls.sh"
step "3 T134 objectness (CPU) -> stage4/pred_..._objg.csv"
[ -f "$W/stage4/pred_MS_bgT1_t90_flat_allR_lgbmT1_mean_objg.csv" ] || bash "$REPO/scripts/experiments/run_t134.sh"
step "4 t51 bản nộp (objg α 1.25 γ 0.5) -> outputs/t51_best/results_final.csv"
python -u "$V/stage3/t51_submit.py" --preds MS_bgT1_t90_flat_allR_lgbmT1_mean_objg --topk 8 --box 100 --dedup 8 --merge_px 16 --la_tau 1 \
  --alpha 1.25 --gamma 0.5 --out t51_best
echo "=== DONE best"
