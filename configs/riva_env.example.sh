# Sao chép thành riva_env.sh (cùng thư mục) rồi sửa đường dẫn cho máy của bạn.  cp riva_env.example.sh riva_env.sh
# KHỐI 1. Dữ liệu đầu vào.
# ---- dữ liệu RIVA (Track A) ----
export RIVA_IMG_DIR=/path/to/riva_preliminar/images            # có thư mục con train/ val/ test/
export RIVA_ANN_DIR=/path/to/riva_preliminar/annotations       # train.csv, val.csv
export RIVA_FINAL_IMG_DIR=/path/to/riva_final_evaluation/test  # ảnh test final (Kaggle)
# KHỐI 2. Nơi ghi kết quả.
# ---- thư mục làm việc / kết quả (tự tạo) ----
export RIVA3_WORK=/path/to/work/riva_pipeline_3                # file trung gian, checkpoint
export RIVA3_OUT=/path/to/outputs/pipeline_3                   # bảng, hình, file nộp
export RIVA_MASK_DIR=$RIVA3_WORK/RIVA_mask                     # mask nhân CellposeSAM (stage 0 tạo)
# KHỐI 3. Trọng số mô hình có sẵn.
# ---- trọng số ----
export RIVA_UNI2_DIR=/path/to/checkpoints/uni2-h               # pytorch_model.bin của UNI2-h (HF: MahmoodLab/UNI2-h, cần xin quyền)
export CODETR_HOME=/path/to/codetr_home                        # scripts/setup_top1.sh clone Co-DETR vào đây
# KHỐI 3b. Cách chia 5 fold mà mô hình cuối đã dùng (sklearn bản khác có thể chia ra khác, nên đọc từ file).
export RIVA_FOLD_MAP=/path/to/repo/splits/folds.json
# KHỐI 4. Tên 2 môi trường conda (Co-DETR cần môi trường riêng).
# ---- môi trường conda ----
export RIVA_CONDA_ENV=riva                                     # env chính (requirements.txt)
export CODETR_CONDA_ENV=codetr                                 # env riêng cho Co-DETR (scripts/setup_top1.sh)
