# RIVA Track A, ver8: Co-DETR của đội top 1 và mô hình tính đối tượng

Phát hiện và phân loại nhân tế bào cổ tử cung theo 8 lớp Bethesda trên ảnh phết Pap của **RIVA Cervical Cytology Challenge (ISBI 2026), Track A**.
Điểm chấm là mAP50-95 với box cố định 100 × 100 px.
Mỗi version là một nhánh; bản tốt nhất ở nhánh `ver10` (final 0,22294).

| Mô hình | mAP val | mAP final (Kaggle) |
|---|---|---|
| Chưa có tính đối tượng | 0,2378 | 0,19125 |
| **ver8** | **0,2465 (*)** | **0,19864** |
| Co-DETR chạy một mình | 0,2440 | 0,20934 |

AP từng lớp, confusion matrix và ablation: [results/bang_diem.txt](results/bang_diem.txt).

## Thay đổi so với ver7

- Co-DETR của đội Kong thành Co-DETR (ViT-L) của đội jht010312, chỉ học trên tập train.
- Thêm mô hình tính đối tượng: LightGBM trên đặc trưng Tier66 và ngữ cảnh ảnh.
- Chấm lại điểm phát hiện: `det_mới = √(det × s)`.

## Kiến trúc

![Kiến trúc](kien_truc.png)

| Bước | Nội dung |
|---|---|
| 0. Chuẩn bị | mask CellposeSAM, bảng nhân, độ lệch nhãn |
| 1. Định vị | RT-DETR-X + P2 (ảnh train); Co-DETR top 1 đóng băng, bỏ nhãn lớp của nó (val / test / final) |
| 2. Phân loại | UNI2-h + LoRA, head v5, head cây LightGBM 5 seed |
| 3. Hậu xử lý | tính đối tượng, α = 1,25, γ = 0,5, gộp nút 16 px, ghi top-8 lớp, bỏ trùng 8 px |

## Cấu trúc thư mục

```
├── configs/          riva_env.example.sh (đường dẫn máy), rtdetr-x-p2.yaml
├── splits/           fold0..4.csv, val.csv, folds.json (cách chia đã dùng); folds_sklearn161.json chỉ cho thí nghiệm SupCon
├── scripts/          run.sh (chạy trọn ver8), stage0…stage3; experiments/ cho thí nghiệm phụ
├── src/
│   ├── config.py     đường dẫn, 8 lớp, hằng số
│   ├── stage0/       mask, bảng nhân, độ lệch nhãn
│   ├── stage1/       rt-detr/, co-detr/, gắn nhãn vào nút
│   ├── stage2/       UNI2-h + LoRA, đặc trưng, head cây
│   ├── stage3/       tính đối tượng, hậu xử lý, tạo file nộp
│   ├── experiments/  thí nghiệm phụ
│   └── EDA_dataset.ipynb   khảo sát dữ liệu
├── riva_metrics/     bộ chấm điểm của ban tổ chức
└── results/          bảng điểm; chi_tiet/ là cấu hình và mAP val của từng lần chạy
```

Các thư mục `data/`, `checkpoints/`, `work/`, `outputs/`, `logs/` có trên máy nhưng git bỏ qua.

## Cài đặt

```bash
conda create -n riva python=3.11 -y && conda activate riva
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # chọn bản CUDA hợp GPU
pip install -r requirements.txt
cp configs/riva_env.example.sh configs/riva_env.sh      # rồi sửa đường dẫn
bash scripts/setup_top1.sh                              # môi trường riêng cho Co-DETR (torch 1.11)
```

## Dữ liệu và trọng số (tự tải, không kèm trong repo)

| Thứ cần có | Nơi lấy | Biến môi trường |
|---|---|---|
| Ảnh `images/{train,val,test}/*.png` | cuộc thi RIVA | `RIVA_IMG_DIR` |
| Nhãn `train.csv`, `val.csv` | cuộc thi RIVA | `RIVA_ANN_DIR` |
| Ảnh vòng final | cuộc thi RIVA | `RIVA_FINAL_IMG_DIR` |
| UNI2-h (`pytorch_model.bin`) | [MahmoodLab/UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h), cần xin quyền | `RIVA_UNI2_DIR` |
| Co-DETR Track A của đội jht010312 | [peter-fei/ISBI-RIVA](https://github.com/peter-fei/ISBI-RIVA) | `TOP1_CKPT` |

## Chạy

Chạy từ gốc repo. Bước nào có kết quả rồi thì tự bỏ qua.

```bash
mkdir -p logs
bash scripts/run.sh 2>&1 | tee logs/run.log
```

## Lưu ý

- (*) Val không độc lập: mô hình tính đối tượng học trên nút val. Val sạch là 0,2378.
- Vượt hạng 1 bảng xếp hạng (0,19374) nhưng vẫn thua chính Co-DETR chạy một mình (0,20934), vì tầng 2 thay hẳn nhãn của Co-DETR. ver9 sửa điểm này.
- `run_all_stage.sh` là luồng của ver7 (Co-DETR đội Kong); muốn ra kết quả ver8 thì dùng `run.sh`.
- Đặt `RIVA_FOLD_MAP` trỏ vào `splits/folds.json` để chia fold đúng như lúc huấn luyện.
- Nhánh này được giữ để tra cứu: chỉ sắp lại thư mục và đường dẫn, thuật toán không đổi, chưa chạy lại từ đầu sau khi sắp.
- Chỉ dùng dữ liệu RIVA để huấn luyện.

## Nguồn

- Co-DETR Track A: đội jht010312, [peter-fei/ISBI-RIVA](https://github.com/peter-fei/ISBI-RIVA); mã nguồn Co-DETR: [Sense-X/Co-DETR](https://github.com/Sense-X/Co-DETR).
- Đặc trưng Tier66: đội Kong, [YanKong0408/Center-DETR](https://github.com/YanKong0408/Center-DETR) (Apache-2.0).
- UNI2-h: [MahmoodLab](https://huggingface.co/MahmoodLab), chỉ dùng cho nghiên cứu phi thương mại.
- RT-DETR: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Cellpose-SAM: [MouseLand/cellpose](https://github.com/MouseLand/cellpose).
- `riva_metrics/`: bộ chấm điểm của ban tổ chức RIVA, [LIA-DiTella/RIVA-CCC-ISBI2026](https://github.com/LIA-DiTella/RIVA-CCC-ISBI2026).
