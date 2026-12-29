# RIVA Track A, ver2: pipeline 5 tầng

Phát hiện và phân loại nhân tế bào cổ tử cung theo 8 lớp Bethesda trên ảnh phết Pap của **RIVA Cervical Cytology Challenge (ISBI 2026), Track A**.
Điểm chấm là mAP50-95 với box cố định 100 × 100 px.
Mỗi version là một nhánh; bản tốt nhất ở nhánh `ver10` (final 0,22294).

| Mô hình | mAP val | mAP final (Kaggle) |
|---|---|---|
| **ver2 (bản nộp gốc)** | **0,1695** | **0,1223** |
| ver2 + bỏ trùng 8 px | chưa đo | 0,1248 |

AP từng lớp, confusion matrix và ablation: [results/bang_diem.txt](results/bang_diem.txt).

## Thay đổi so với ver1

- Thêm tầng hiệu chỉnh tâm U-Net, FusionNet 3 cỡ vùng cắt và nhánh phổ FFT, độ lệch nhãn.
- Đổi RT-DETR-L thành RT-DETR-X + P2, UNI thành UNI2-h, GNN thành Graph Transformer.

## Kiến trúc

![Kiến trúc](kien_truc.png)

| Bước | Nội dung |
|---|---|
| 1. Định vị | RT-DETR-X có nhánh P2 (tự huấn luyện, mAP50-95 không xét lớp 0,5547) |
| 2. Sửa tâm | U-Net (bộ mã hóa ResNet-34) trên vùng cắt 128 px |
| 3. Phân loại | FusionNet cross-attention trên token UNI2-h đóng băng ở 64 / 128 / 256 px, thêm ảnh xám + FFT |
| 4. Đồ thị | Graph Transformer trên đồ thị nhân |
| 5. Tạo file nộp | cộng lại độ lệch nhãn, bỏ trùng |

## Cấu trúc thư mục

```
├── configs/          riva_env.example.sh (đường dẫn máy), rtdetr-x-p2.yaml (kiến trúc RT-DETR)
├── splits/           fold0..4.csv, val.csv, folds.json: cách chia theo slide đã dùng
├── scripts/          run.sh           chạy trọn pipeline
├── src/
│   ├── config.py     đường dẫn, 8 lớp, hằng số
│   ├── t10–t19       dữ liệu, bộ phát hiện, gộp điểm, gắn nhãn vào nút
│   ├── t21–t42       token UNI2-h, FusionNet, Graph Transformer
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

- Ngữ cảnh quanh nhân quan trọng nhất; đồ thị và FFT gần như không đóng góp, nên bị bỏ ở ver3.
- Tâm đặt hoàn hảo cũng chỉ tăng khoảng 0,010 mAP.
- `run.sh` đã bật sẵn bỏ trùng 8 px, ứng với dòng final 0,1248.
- `splits/` là cách chia fold đã dùng (scikit-learn 1.9). Code tự chia lại bằng `StratifiedGroupKFold`; bản scikit-learn khác có thể chia khác.
- Nhánh này được giữ để tra cứu: chỉ sắp lại thư mục và đường dẫn, thuật toán không đổi, chưa chạy lại từ đầu sau khi sắp.
- Chỉ dùng dữ liệu RIVA để huấn luyện.

## Nguồn

- UNI2-h: [MahmoodLab](https://huggingface.co/MahmoodLab), chỉ dùng cho nghiên cứu phi thương mại.
- RT-DETR: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Cellpose-SAM: [MouseLand/cellpose](https://github.com/MouseLand/cellpose).
- `riva_metrics/`: bộ chấm điểm của ban tổ chức RIVA, [LIA-DiTella/RIVA-CCC-ISBI2026](https://github.com/LIA-DiTella/RIVA-CCC-ISBI2026).
