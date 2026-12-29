# RIVA Track A, ver1: mạng đồ thị GNN trên đồ thị nhân

Phát hiện và phân loại nhân tế bào cổ tử cung theo 8 lớp Bethesda trên ảnh phết Pap của **RIVA Cervical Cytology Challenge (ISBI 2026), Track A**.
Điểm chấm là mAP50-95 với box cố định 100 × 100 px.
Mỗi version là một nhánh; bản tốt nhất ở nhánh `ver10` (final 0,22294).

| Mô hình | mAP val | mAP final (Kaggle) |
|---|---|---|
| **ver1: GATv2, mỗi nút 1 lớp** | **0,0853** | chưa nộp |
| GATv2, ghi top-8 lớp (chỉ để so) | 0,1287 | chưa nộp |

AP từng lớp, confusion matrix và ablation: [results/bang_diem.txt](results/bang_diem.txt).

## Ý tưởng

- Bản đầu tiên, làm mốc xuất phát.
- Giả thuyết: nhãn của một nhân phụ thuộc nhãn các nhân lân cận.

## Kiến trúc

![Kiến trúc](kien_truc.png)

| Bước | Nội dung |
|---|---|
| Định vị | RT-DETR-L; ghép với nhãn gốc bằng Hungarian, ngưỡng 15 px |
| Chuẩn bị ảnh | chuẩn hóa màu StainNet; mỗi nhân cắt 2 vùng 100 px và 300 px |
| Giai đoạn 1 | UNI đóng băng, cross-attention giữa hai vùng, xác suất 8 lớp |
| Giai đoạn 2 | đồ thị k = 8 láng giềng gần nhất, GNN (GATv2), focal loss |
| Điểm | điểm phát hiện × xác suất lớp |

## Cấu trúc thư mục

```
├── splits/           fold0..4.csv, val.csv, folds.json: cách chia theo slide đã dùng
├── src/
│   ├── README.md     bảng từng file s01…s25 và thứ tự chạy
│   ├── s01–s12       pipeline chính
│   ├── s13–s22       phân tích thêm
│   ├── s23–s25       đo val, tạo file nộp, vẽ đồ thị huấn luyện
│   ├── ablation_study/     thí nghiệm phụ
│   └── EDA_dataset.ipynb   khảo sát dữ liệu
├── GIAI_THICH.md     giải thích chi tiết ver1
├── riva_metrics/     bộ chấm điểm của ban tổ chức
└── results/          bảng điểm, đồ thị huấn luyện
```

Các thư mục `data/`, `checkpoints/`, `work/`, `outputs/`, `logs/` có trên máy nhưng git bỏ qua.

## Cài đặt

```bash
conda create -n riva python=3.11 -y && conda activate riva
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # chọn bản CUDA hợp GPU
pip install -r requirements.txt
```

## Dữ liệu và trọng số (tự tải, không kèm trong repo)

| Thứ cần có | Nơi lấy | Biến môi trường |
|---|---|---|
| Ảnh `images/{train,val,test}/*.png` | cuộc thi RIVA | `RIVA_IMG_DIR` |
| Nhãn `train.csv`, `val.csv` | cuộc thi RIVA | `RIVA_ANN_DIR` |
| Ảnh vòng final | cuộc thi RIVA | `RIVA_FINAL_IMG_DIR` |
| UNI (`pytorch_model.bin`) | [MahmoodLab/UNI](https://huggingface.co/MahmoodLab/UNI), cần xin quyền | `RIVA_UNI_DIR` |
| StainNet đã tinh chỉnh | trọng số tự huấn luyện, chưa công bố | `RIVA_STAINNET` |

## Chạy

Chạy từ gốc repo.

```bash
mkdir -p logs
python src/s02_detector.py prepare
python src/s02_detector.py train --epochs 30 --imgsz 640 --batch 4
python src/s02_detector.py predict --splits train val test --conf 0.05
python src/s03_match_gt.py --source rtdetr
python src/s06_extract_tokens.py
python src/s07_stage1_encoder.py --epochs 8
python src/s08_node_features.py
python src/s11_stage2_train.py --all --epochs 30
python src/s12_postprocess.py --gnn gatv2
```

Từng file làm gì: [src/README.md](src/README.md).

## Lưu ý

- GNN không vượt bộ phân loại từng nhân của giai đoạn 1 (macro-F1 trên val 0,3370 so với 0,3380), nên bỏ từ ver3.
- Chưa có điểm final vì chưa nộp bản này.
- `splits/` là cách chia fold đã dùng (scikit-learn 1.9). Code tự chia lại bằng `StratifiedGroupKFold`; bản scikit-learn khác có thể chia khác.
- Nhánh này được giữ để tra cứu: chỉ sắp lại thư mục và đường dẫn, thuật toán không đổi, chưa chạy lại từ đầu sau khi sắp.
- StainNet được tinh chỉnh trên ảnh RIVA và CRIC; mô hình phân loại chỉ học trên RIVA.

## Nguồn

- UNI: [MahmoodLab](https://huggingface.co/MahmoodLab), chỉ dùng cho nghiên cứu phi thương mại.
- RT-DETR: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- `riva_metrics/`: bộ chấm điểm của ban tổ chức RIVA, [LIA-DiTella/RIVA-CCC-ISBI2026](https://github.com/LIA-DiTella/RIVA-CCC-ISBI2026).
