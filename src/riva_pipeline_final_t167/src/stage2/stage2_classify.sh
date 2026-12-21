#!/bin/bash
# STAGE 2 · PHÂN LOẠI TỪNG TẾ BÀO.
#   v5: UNI2-h (ViT-H/14) + LoRA rank 2 (Q, V), crop 224 px quanh tâm, head 9 lớp (8 Bethesda + NỀN; nhãn mềm IoU kiểu VarifocalNet), 5 fold theo slide.
#   v6: head cây HGB (300 vòng, sâu 3, lr .05, lá >= 40) trên [log p v5 (10), PCA64 của z, A: nhân so với ảnh + mật độ (5), B: hình thái nhân (7),
#       R: z và log p TRỪ mặt bằng ẢNH (73)]; học trên nút TRAIN (OOF 5 fold, RT-DETR), dự đoán trên nút Co-DETR của val / test / final.
# GPU ~8–12 giờ (train 5 fold) + ~1–2 giờ (predict); CPU ~30 phút (t76, t90). Ra: stage4/pred_MS_bgC_t90_flat_allR_cw0.csv
# Chạy từ gốc repo:  nohup bash src/stage2/stage2_classify.sh > logs/stage2.log 2>&1 &
# DETECTOR=own: bản TỰ LÀM HOÀN TOÀN (RT-DETR cho mọi split, không dùng trọng số đội Kong) -> pred_MS_bg_t90_flat_allR_cw0 (final 0.17762 với hậu xử lý v8).
# DETECTOR=own: dùng detector tự train thay cho Co-DETR.
source "$(dirname "$0")/../_common.sh"; set -e; DETECTOR=${DETECTOR:-codetr}
if [ "$DETECTOR" = own ]; then SV=ms_bg; NODES=nodes.csv; B=MS_bg; else SV=ms_bgC; NODES=nodes_codetr.csv; B=MS_bgC; fi
# BƯỚC 2.1. Thống kê hình thái nhân.
step "2.1 thống kê hình thái nhân (train) -> morph_stats.json"; [ -f "$W/morph_stats.json" ] || python -u "$SRC/stage2/morph_stats.py" --nodes nodes.csv
# BƯỚC 2.2. Train v5 (UNI2-h + LoRA), 5 fold.
step "2.2 train v5 (5 fold) -> $W/ms_bg/fold*.pt"
for f in 0 1 2 3 4; do
  [ -f "$W/ms_bg/fold$f.pt" ] || python -u "$SRC/stage2/t62_mslora.py" --save ms_bg --views ctx:224:224 --bg --neg_ratio 1 --sel_auc 1 --folds $f
done
# BƯỚC 2.3. v5 dự đoán trên ảnh train, mỗi ảnh dùng mô hình chưa học ảnh đó.
step "2.3 v5 dự đoán OOF trên nút TRAIN (RT-DETR) -> pred_MS_bg_oofall"
[ -f "$W/stage4/pred_MS_bg_oofall.csv" ] || python -u "$SRC/stage2/t62_mslora.py" --save ms_bg --predict --oof --oof_all --pred_name MS_bg_oofall --splits train
# BƯỚC 2.4. v5 dự đoán trên val / test / final rồi lấy trung bình 5 fold.
step "2.4 v5 dự đoán trên nút $NODES (val / test / final), từng fold"
[ "$SV" = ms_bg ] || ln -sfn "$W/ms_bg" "$W/$SV"
for f in 0 1 2 3 4; do
  [ -f "$W/stage4/pred_${B}_f$f.csv" ] || python -u "$SRC/stage2/t62_mslora.py" --save $SV --nodes $NODES --predict --pred_name ${B}_f$f --splits val test --folds $f
done
python -u "$SRC/stage2/t123_avg_folds.py" --name $B
# BƯỚC 2.5. Xuất đặc trưng.
step "2.5 đặc trưng cho head cây (t76 dump: z, hình thái, ngữ cảnh ảnh)"
python -u "$SRC/stage2/t76_gnn_context.py" dump --save $SV --oof MS_bg_oofall --base $B
# BƯỚC 2.6. Head dạng cây (bản cũ v6, bản cuối không dùng).
step "2.6 v6: head cây HGB (t90 flat_allR) -> pred_${B}_t90_flat_allR_cw0"
python -u "$SRC/stage2/t90_group_tree.py" --save $SV --oof MS_bg_oofall --base $B --base_fold "${B}_f{f}" --cfg flat_allR --suffix _cw0 --write
step "DONE STAGE 2"
