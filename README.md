# RIVA Track A, ver4: thêm lớp nền và chỉnh logit

Phát hiện và phân loại nhân tế bào cổ tử cung theo 8 lớp Bethesda trên ảnh phết Pap của **RIVA Cervical Cytology Challenge (ISBI 2026), Track A**.
Điểm chấm là mAP50-95 với box cố định 100 × 100 px.
Mỗi version là một nhánh; bản tốt nhất ở nhánh `ver10` (final 0,22294).

| Mô hình | mAP val | mAP final (Kaggle) |
|---|---|---|
| Chưa chỉnh logit (τ = 0) | 0,1928 | 0,15901 |
| **ver4 (τ = 1)** | **0,2006** | **0,16221** |

AP từng lớp, confusion matrix và ablation: [results/bang_diem.txt](results/bang_diem.txt).

## Thay đổi so với ver3

- Head 8 lớp thành 9 lớp, lớp thứ 9 là nền (gọi là head v5).
- Nhãn mềm theo IoU; xa nhân quá 33 px thì là nền hoàn toàn.
- Học trên mọi nút RT-DETR phát hiện, không chỉ nút khớp nhãn.
- Chỉnh logit theo tần suất lớp, τ = 1.

## Kiến trúc

![Kiến trúc](kien_truc.png)

| Bước | Nội dung |
|---|---|
| 1. Định vị | RT-DETR-X có nhánh P2 (tự huấn luyện, mAP50-95 không xét lớp 0,5547) |
| 2. Phân loại | vùng cắt 224 px → UNI2-h + LoRA hạng 2 → head 9 lớp, 5 fold |
| 3. Tính điểm | `conf = det^α × p(lớp \| tế bào) × p_tế_bào^γ`, chung cho mọi lớp |
| 4. Hậu xử lý | gộp nút 16 px, ghi top-8 lớp, bỏ trùng 8 px |

## Cấu trúc thư mục

```
├── configs/          riva_env.example.sh (đường dẫn máy), rtdetr-x-p2.yaml (kiến trúc RT-DETR)
├── splits/           fold0..4.csv, val.csv, folds.json: cách chia theo slide đã dùng
├── scripts/          run.sh           chạy trọn pipeline
├── src/
│   ├── config.py     đường dẫn, 8 lớp, hằng số
│   ├── t10–t19       dữ liệu, bộ phát hiện, gộp điểm, gắn nhãn vào nút
│   ├── t62_mslora.py huấn luyện và dự đoán UNI2-h + LoRA, head 9 lớp
│   ├── t51_submit.py hậu xử lý, chấm val, tạo file nộp
│   ├── stages/       mask CellposeSAM và script gộp bước
│   ├── ablation_study/     thí nghiệm phụ
│   └── EDA_dataset.ipynb   khảo sát dữ liệu
├── riva_metrics/     bộ chấm điểm của ban tổ chức
└── results/          bảng điểm
```

Các thư mục `data/`, `checkpoints/`, `work/`, `outputs/`, `logs/` có trên máy nhưng git bỏ qua.

## Cài đặt

```bash
conda create -n riva python=3.11 -y && conda activate riva
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # chọn bản CUDA hợp GPU
pip install -r requirements.txt
cp configs/riva_env.example.sh configs/riva_env.sh      # không bắt buộc; bỏ qua thì dùng data/, work/, outputs/ trong repo
```

## Dữ liệu và trọng số (tự tải, không kèm trong repo)

| Thứ cần có | Nơi lấy | Biến môi trường |
|---|---|---|
| Ảnh `images/{train,val,test}/*.png` | cuộc thi RIVA | `RIVA_IMG_DIR` |
| Nhãn `train.csv`, `val.csv` | cuộc thi RIVA | `RIVA_ANN_DIR` |
| Ảnh vòng final | cuộc thi RIVA | `RIVA_FINAL_IMG_DIR` |
| UNI2-h (`pytorch_model.bin`) | [MahmoodLab/UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h), cần xin quyền | `RIVA_UNI2_DIR` |

## Chạy

Chạy từ gốc repo. Bước nào có kết quả rồi thì tự bỏ qua.

```bash
mkdir -p logs
bash scripts/run.sh 2>&1 | tee logs/run.log
```

## Lưu ý

- Lớp nền là thay đổi có giá trị lâu dài nhất: final từ 0,1427 lên 0,15901, và được giữ đến bản cuối.
- `splits/` là cách chia fold đã dùng (scikit-learn 1.9). Code tự chia lại bằng `StratifiedGroupKFold`; bản scikit-learn khác có thể chia khác.
- Nhánh này được giữ để tra cứu: chỉ sắp lại thư mục và đường dẫn, thuật toán không đổi, chưa chạy lại từ đầu sau khi sắp.
- Chỉ dùng dữ liệu RIVA để huấn luyện.

## Nguồn

- UNI2-h: [MahmoodLab](https://huggingface.co/MahmoodLab), chỉ dùng cho nghiên cứu phi thương mại.
- RT-DETR: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Cellpose-SAM: [MouseLand/cellpose](https://github.com/MouseLand/cellpose).
- `riva_metrics/`: bộ chấm điểm của ban tổ chức RIVA, [LIA-DiTella/RIVA-CCC-ISBI2026](https://github.com/LIA-DiTella/RIVA-CCC-ISBI2026).
