# RIVA Track A, ver5: head cây HGB và đặc trưng ngữ cảnh ảnh

Phát hiện và phân loại nhân tế bào cổ tử cung theo 8 lớp Bethesda trên ảnh phết Pap của **RIVA Cervical Cytology Challenge (ISBI 2026), Track A**.
Điểm chấm là mAP50-95 với box cố định 100 × 100 px.
Mỗi version là một nhánh; bản tốt nhất ở nhánh `ver10` (final 0,22294).

| Mô hình | mAP val | mAP final (Kaggle) |
|---|---|---|
| Chưa có nhóm R | 0,2121 | 0,17157 |
| **ver5** | **0,2203** | **0,17553** |

AP từng lớp, confusion matrix và ablation: [results/bang_diem.txt](results/bang_diem.txt).

## Thay đổi so với ver4

- Thêm head cây HGB thay xác suất lớp của head v5; xác suất tế bào / nền giữ như ver4.
- Nhóm A: nhân so với ảnh (kích thước, mật độ).
- Nhóm B: hình thái nhân từ mask CellposeSAM.
- Nhóm R: đặc trưng và log p trừ trung bình của chính ảnh.

## Kiến trúc

![Kiến trúc](kien_truc.png)

| Bước | Nội dung |
|---|---|
| 1. Định vị | RT-DETR-X có nhánh P2 (tự huấn luyện, mAP50-95 không xét lớp 0,5547) |
| 2. Phân loại | UNI2-h + LoRA, head v5 như ver4 |
| 3. Head cây | HGB (300 vòng, sâu 3) trên log p, PCA64, A, B, R |
| 4. Hậu xử lý | gộp nút 16 px, ghi top-8 lớp, bỏ trùng 8 px, τ = 1 |

## Cấu trúc thư mục

```
├── configs/          riva_env.example.sh (đường dẫn máy), rtdetr-x-p2.yaml (kiến trúc RT-DETR)
├── splits/           fold0..4.csv, val.csv, folds.json: cách chia theo slide đã dùng
├── scripts/          run.sh (chạy trọn pipeline); ablation_study/ cho thí nghiệm phụ
├── src/
│   ├── config.py     đường dẫn, 8 lớp, hằng số
│   ├── t10–t19       dữ liệu, bộ phát hiện, gộp điểm, gắn nhãn vào nút
│   ├── t62_mslora.py UNI2-h + LoRA, head 9 lớp
│   ├── t76_gnn_context.py  đặc trưng cho head cây
│   ├── codetr/       chạy thử Co-DETR
│   ├── t51_submit.py hậu xử lý, chấm val, tạo file nộp
│   ├── stages/       mask CellposeSAM và script gộp bước
│   ├── ablation_study/     head cây (t90_group_tree.py) và thí nghiệm phụ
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

- Đặc trưng tương đối theo ảnh (nhóm R) giữ được lợi ích trên tập final, đặc trưng tuyệt đối thì không.
- `splits/` là cách chia fold đã dùng (scikit-learn 1.9). Code tự chia lại bằng `StratifiedGroupKFold`; bản scikit-learn khác có thể chia khác.
- Nhánh này được giữ để tra cứu: chỉ sắp lại thư mục và đường dẫn, thuật toán không đổi, chưa chạy lại từ đầu sau khi sắp.
- Chỉ dùng dữ liệu RIVA để huấn luyện.

## Nguồn

- UNI2-h: [MahmoodLab](https://huggingface.co/MahmoodLab), chỉ dùng cho nghiên cứu phi thương mại.
- RT-DETR: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Cellpose-SAM: [MouseLand/cellpose](https://github.com/MouseLand/cellpose).
- `riva_metrics/`: bộ chấm điểm của ban tổ chức RIVA, [LIA-DiTella/RIVA-CCC-ISBI2026](https://github.com/LIA-DiTella/RIVA-CCC-ISBI2026).
