#!/bin/bash
# v3 · 5 tầng: RT-DETR-X+P2 -> hiệu chỉnh tâm -> token UNI2-h 3 crop + FFT -> FusionNet -> Graph Transformer -> t51 (final 0.1223, + dedup 8 px = 0.1248)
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

step "2 token UNI2-h (3 crop) -> work/tokens";            have tokens || python -u "$V/t21_tokens.py"
step "3.1 tầng 3 FusionNet 5 fold -> work/stage3";        have stage3/oof.csv || python -u "$V/t32_stage3.py" --epochs 15
step "3.2 đặc trưng nút -> work/node_feats";              have node_feats || python -u "$V/t33_node_feats.py"
step "4 Graph Transformer B, C -> stage4/pred_{B,C}_s0.csv"
python "$V/t41_propagate.py"
have stage4/pred_B_s0.csv || python -u "$V/t42_graph.py" --model B --epochs 30
have stage4/pred_C_s0.csv || python -u "$V/t42_graph.py" --model C --epochs 30 --seed 0
step "5 t51 -> outputs/t51_v3/results_final.csv"
python -u "$V/t51_submit.py" --preds C_s0 B_s0 --dedup 8 --out t51_v3
echo "=== DONE v3"
