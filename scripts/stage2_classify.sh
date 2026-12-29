#!/bin/bash
# STAGE 2 · TẦNG 2: CHUẨN BỊ CHO HỌC ĐẦU-CUỐI (tầng 2a v5 + đặc trưng cố định tầng 2b). Việc học đầu-cuối nằm ở stage 3.
#   data_preparation/           crop 224 quanh nút, bảng mẫu GT / mềm / nền, Dataset (chạy TRƯỚC 2a)
#   stage_2a_uni2h_lora/        UNI2-h ❄ + LoRA ● + head v5 (9 lớp có nền), 5 fold theo slide; đọc file dự đoán, chọn nút
#   stage_2b_morphology/        CellposeSAM, NuClick, Tier66 tại mọi nút + so trong ảnh
#   stage_2c_probability_calibration/  khối hiệu chỉnh (chỉ được học ở stage 3)
# GPU ~8–12 giờ (train 5 fold) + ~1–2 giờ (dự đoán, NuClick). NuClick cần gói MONAI tại $BUNDLE.
# Chạy từ gốc repo:  bash scripts/stage2_classify.sh 2>&1 | tee logs/stage2.log
source "$(dirname "$0")/_common.sh"; set -e
BUNDLE=${BUNDLE:-$HOME/riva/monai_bundles}
S2="$SRC/stage2"
# BƯỚC 2.1. Train tầng 2a (v5), mỗi fold một lần chạy (bỏ qua fold đã có).
step "2.1 train UNI2-h + LoRA + head v5 (5 fold) -> $W/ms_bg/fold*.pt"
for f in 0 1 2 3 4; do
  [ -f "$W/ms_bg/fold$f.pt" ] || python -u "$S2/stage_2a_uni2h_lora/train_uni2h_lora.py" --save ms_bg --folds $f
done
# BƯỚC 2.2. v5 dự đoán trên nút TRAIN, mỗi ảnh dùng model fold chưa học ảnh đó (OOF).
step "2.2 v5 dự đoán OOF trên nút train (RT-DETR) -> pred_MS_bg_oofall"
[ -f "$W/stage4/pred_MS_bg_oofall.csv" ] || python -u "$S2/stage_2a_uni2h_lora/predict_uni2h_lora.py" --save ms_bg --oof --pred_name MS_bg_oofall --splits train
# BƯỚC 2.3. v5 trên nút Co-DETR (val / test), trung bình 5 fold, chọn nút đại diện -> t76/ms_bgT1/{keepers,members}.csv.
step "2.3 v5 trên nút Co-DETR + chọn nút (run_v5_on_codetr_nodes.sh)"
bash "$SCRIPTS/run_v5_on_codetr_nodes.sh"
# BƯỚC 2.4. Thống kê chuẩn hoá hình thái nhân CellposeSAM (trên tế bào có nhãn của ảnh train).
step "2.4 thống kê hình thái nhân -> morph_stats.json"
python -u "$S2/stage_2b_morphology/morph_stats.py" --nodes nodes.csv           # bỏ qua nếu morph_stats.json đã có
# BƯỚC 2.5. Đặc trưng cố định tầng 2b cho mọi nút: CellposeSAM, Tier66, NuClick + nhãn Confidence.
step "2.5 hình thái nhân cho mọi nút -> t76/ms_bgT1/{morph,t66,nc,nc_tgt}.npy"
python -u "$S2/stage_2b_morphology/compute_morphology_features.py" nodes --save ms_bgT1 --bundle "$BUNDLE"
step "DONE STAGE 2"
