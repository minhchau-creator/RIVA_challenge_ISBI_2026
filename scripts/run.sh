#!/bin/bash
# v8 · v6 + hậu xử lý riêng từng lớp: gộp 20 px, α riêng (ENDO, INFL .5; LSIL, NILM .75), γ riêng HSIL / ASCH 2.5 (final 0.17762 — tốt nhất với detector tự train)
# Chạy từ bất kỳ đâu:  bash scripts/run.sh            (mọi bước có kết quả rồi thì tự bỏ qua)
# Đổi đường dẫn bằng biến môi trường trước khi chạy (mặc định: dữ liệu ở data/, kết quả ở work/ và outputs/).
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; V="$REPO/src"; cd "$REPO"
[ -f configs/riva_env.sh ] && source configs/riva_env.sh     # tuỳ chọn: đường dẫn riêng của máy
export RIVA3_WORK=${RIVA3_WORK:-$REPO/work}                     # csv trung gian + checkpoint tự train
export RIVA3_OUT=${RIVA3_OUT:-$REPO/outputs}                    # bảng, hình, file nộp
export RIVA_UNI2_DIR=${RIVA_UNI2_DIR:-$REPO/checkpoints/uni2-h}
export RIVA_METRICS_DIR=${RIVA_METRICS_DIR:-$REPO/riva_metrics}
export RIVA_IMG_DIR=${RIVA_IMG_DIR:-$REPO/data/riva_preliminar/images}
export RIVA_ANN_DIR=${RIVA_ANN_DIR:-$REPO/data/riva_preliminar/annotations}
export RIVA_FINAL_IMG_DIR=${RIVA_FINAL_IMG_DIR:-$REPO/data/riva_final_evaluation/test}
export RIVA_MASK_DIR=${RIVA_MASK_DIR:-$REPO/data/preprocessed_data/RIVA_mask}
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
mkdir -p "$RIVA3_WORK" "$RIVA3_OUT"; W=$RIVA3_WORK
step() { echo; echo "=== $* $(date +%T)"; }
have() { [ -e "$W/$1" ] && echo "   (đã có $1, bỏ qua)"; }

step "0.1 mask nhân CellposeSAM -> $RIVA_MASK_DIR"
[ -d "$RIVA_MASK_DIR/train" ] || python -u "$V/stages/s00_cellpose_masks.py" --splits train val test final
step "0.2 bảng nhân -> nuclei.csv";            have nuclei.csv      || python -u "$V/t10_nuclei.py"
step "0.3 độ lệch toạ độ nhãn -> label_bias.json"; have label_bias.json || python -u "$V/t11_label_bias.py"

step "1 RT-DETR-X + P2 tự train (12 -> 13 -> 15 -> 16/17 -> 18) -> nodes.csv"
have nodes.csv || python -u "$V/stages/stage1_detect.py" --part A

step "2.1 v5: UNI2-h + LoRA, head 9 lớp (8 + nền), 5 fold -> work/ms_bg/fold*.pt"
for f in 0 1 2 3 4; do
  [ -f "$W/ms_bg/fold$f.pt" ] || python -u "$V/t62_mslora.py" --save ms_bg --views ctx:224:224 --bg --neg_ratio 1 --sel_auc 1 --folds $f
done
step "2.2 v5 dự đoán OOF nút train -> stage4/pred_MS_bg_oofall.csv"
have stage4/pred_MS_bg_oofall.csv || python -u "$V/t62_mslora.py" --save ms_bg --predict --oof --oof_all --pred_name MS_bg_oofall --splits train
step "2.3 v5 dự đoán val / test / final từng fold -> trung bình -> stage4/pred_MS_bg.csv"
for f in 0 1 2 3 4; do
  [ -f "$W/stage4/pred_MS_bg_f$f.csv" ] || python -u "$V/t62_mslora.py" --save ms_bg --predict --pred_name MS_bg_f$f --splits val test --folds $f
done
have stage4/pred_MS_bg.csv || python -u "$V/ablation_study/t123_avg_folds.py" --name MS_bg

step "2.4 thống kê hình thái nhân -> morph_stats.json"; have morph_stats.json || python -u "$V/stages/s00_morph_stats.py" --nodes nodes.csv
step "2.5 đặc trưng cho head cây (z, hình thái, ngữ cảnh ảnh) -> work/t76/ms_bg"
python -u "$V/t76_gnn_context.py" dump --save ms_bg --oof MS_bg_oofall --base MS_bg
step "2.6 v6: head cây HGB flat_allR -> stage4/pred_MS_bg_t90_flat_allR_cw0.csv"
python -u "$V/ablation_study/t90_group_tree.py" --save ms_bg --oof MS_bg_oofall --base MS_bg --base_fold "MS_bg_f{f}" --cfg flat_allR --suffix _cw0 --write

step "3 t51 (hậu xử lý v8) -> outputs/t51_v8/results_final.csv"
python -u "$V/t51_submit.py" --preds MS_bg_t90_flat_allR_cw0 --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 20 --gamma 1 --la_tau 1 \
  --alpha_cls ENDO:0.5 INFL:0.5 LSIL:0.75 NILM:0.75 --gamma_cls HSIL ASCH --gamma_c 2.5 --out t51_v8
echo "=== DONE v8"
