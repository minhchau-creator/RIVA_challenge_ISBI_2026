#!/bin/bash
# STAGE 2 · TẦNG 2: CHUẨN BỊ CHO HỌC ĐẦU-CUỐI (v5 + các đặc trưng cố định).
#   v5: UNI2-h + LoRA rank 2 (Q, V), MỘT crop 224 px quanh tâm, head 9 lớp (8 Bethesda + NỀN), 5 fold theo slide.
#   Bước này chỉ tạo checkpoint v5 (điểm khởi đầu của học đầu-cuối) và các file đặc trưng; việc train đầu-cuối nằm ở stage 3.
# GPU ~8–12 giờ (train 5 fold) + ~1–2 giờ (dự đoán, dump). NuClick cần gói MONAI tại $BUNDLE.
# Chạy từ gốc repo:  nohup bash src/stage2/stage2_classify.sh > logs/stage2.log 2>&1 &
source "$(dirname "$0")/../_common.sh"; set -e
BUNDLE=${BUNDLE:-$HOME/riva/monai_bundles}
# BƯỚC 2.1. Thống kê hình thái nhân (trung bình, độ lệch chuẩn trên nhân train).
step "2.1 thống kê hình thái nhân (train) -> morph_stats.json"; [ -f "$W/morph_stats.json" ] || python -u "$SRC/stage2/morph_stats.py" --nodes nodes.csv
# BƯỚC 2.2. Train v5, mỗi fold một lần chạy (bỏ qua fold đã có).
step "2.2 train v5 (5 fold) -> $W/ms_bg/fold*.pt"
for f in 0 1 2 3 4; do
  [ -f "$W/ms_bg/fold$f.pt" ] || python -u "$SRC/stage2/t62_mslora.py" --save ms_bg --views ctx:224:224 --bg --neg_ratio 1 --sel_auc 1 --folds $f
done
# BƯỚC 2.3. v5 dự đoán trên ảnh train, mỗi ảnh dùng mô hình chưa học ảnh đó (OOF).
step "2.3 v5 dự đoán OOF trên nút TRAIN (RT-DETR) -> pred_MS_bg_oofall"
[ -f "$W/stage4/pred_MS_bg_oofall.csv" ] || python -u "$SRC/stage2/t62_mslora.py" --save ms_bg --predict --oof --oof_all --pred_name MS_bg_oofall --splits train
# BƯỚC 2.4. v5 dự đoán trên nút Co-DETR (val / test), lấy trung bình 5 fold, rồi dump z của mọi nút -> t76/ms_bgT1.
step "2.4 v5 trên nút Co-DETR + dump đặc trưng z (run_top1_cls.sh)"
bash "$SRC/experiments/run_top1_cls.sh"
# BƯỚC 2.5. Đặc trưng cố định cho khối hiệu chỉnh: Tier66 (màu, kết cấu) và NuClick (hình dạng nhân) cho mọi nút.
step "2.5 Tier66 + NuClick + nhãn Confidence cho mọi nút -> t76/ms_bgT1/{t66,nc,nc_tgt}.npy"
python -u "$SRC/stage2/t156_advisor.py" prep --save ms_bgT1 --bundle "$BUNDLE"
step "DONE STAGE 2"
