#!/bin/bash
# v4 · bỏ tầng 2–4 của v3: RT-DETR -> UNI2-h LoRA crop 224 (5 fold, chỉ RIVA) -> t51 top-8 + gộp 16 px (final 0.1383 -> 0.1427)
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

step "1.1 dữ liệu detector (box nhãn 50 px)";  have det_yolo/data.yaml || python "$V/t12_det_data.py" --box 50
step "1.2 RT-DETR-X + P2: khởi tạo + train"
ls "$W"/det_runs/rtdetr_x_p2/weights/best.pt >/dev/null 2>&1 || { python "$V/t13_rtdetr.py" init; python -u "$V/t13_rtdetr.py" train --epochs 150 --batch 8 --patience 40; }
step "1.3 dự đoán";                             have raw_rtdetr_x_p2.csv || python "$V/t13_rtdetr.py" predict --splits train val test final
step "1.4 gộp -> fused.csv";                    have fused.csv || python "$V/t15_fuse.py" --raw rtdetr_x_p2
step "1.5 hiệu chỉnh tâm U-Net";                have refiner/best.pt || python -u "$V/t16_refiner.py" --cells fused.csv --epochs 30
have cells.csv || python "$V/t17_refine.py" --cells fused.csv --out cells.csv
step "1.6 nút -> nodes.csv";                    have nodes.csv || python "$V/t18_match_nodes.py" --cells cells.csv
python "$V/t19_eval_loc.py" --cells raw_rtdetr_x_p2.csv fused.csv cells.csv

step "2.1 dữ liệu + lệnh train LoRA 5 fold (cần repo ~/ai4cytology) -> work/lora_folds"
RESEARCH=${RESEARCH:-$HOME/ai4cytology}
have lora_folds/run_train.sh || python "$V/t57_lora_folds.py" --research "$RESEARCH" --ref "$RESEARCH/outputs/lora_full/uni2h/lr3e-4/result.json"
ls "$W"/lora_folds/fold4/lora_head.pth >/dev/null 2>&1 || bash "$W/lora_folds/run_train.sh"
step "2.2 xác suất LoRA cho mọi nút -> work/node_feats_lora"
have node_feats_lora || python "$V/t56_lora_nodes.py" --out node_feats_lora --research "$RESEARCH" --lora_ckpt "$W/lora_folds/fold{f}/lora_head.pth"
step "2.3 ghi pred (không lan truyền) -> stage4/pred_none.csv"
RIVA3_NF=node_feats_lora python "$V/t41_propagate.py" --beta 0 --name none
step "3 t51: chỉ xác suất LoRA, top-8, gộp 16 px mix, dedup 8 -> outputs/t51_v4"
python -u "$V/t51_submit.py" --preds none --lora_w 1 --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --out t51_v4
echo "=== DONE v4"
