# RIVA Track A, ver10: mô hình đầu-cuối (bản tốt nhất)

Phát hiện và phân loại nhân tế bào cổ tử cung theo 8 lớp Bethesda trên ảnh phết Pap của **RIVA Cervical Cytology Challenge (ISBI 2026), Track A**.
Điểm chấm là mAP50-95 với box cố định 100 × 100 px.

| Mô hình | mAP val | mAP final (Kaggle) |
|---|---|---|
| Co-DETR chạy một mình | 0,2440 | 0,20934 |
| **ver10 (nhánh này)** | **0,2504** | **0,22294** |

AP từng lớp, confusion matrix và ablation: [results/bang_diem.txt](results/bang_diem.txt).

## Kiến trúc

![Kiến trúc](kien_truc.png)

Co-DETR của đội jht010312 (hạng 1 Track A) bị đóng băng. Các phần còn lại học chung trong một vòng lặp, một optimizer.

| Stage | Việc | Thành phần | Lệnh |
|---|---|---|---|
| 0 | Chuẩn bị | Mask nhân CellposeSAM, bảng nhân, độ lệch nhãn | `scripts/stage0_prepare.sh` |
| 1 | Định vị nhân | RT-DETR-X + P2 (ảnh train); Co-DETR đóng băng (val / test / final) cho tâm nhân, điểm det, điểm lớp `s_c` | `scripts/stage1_detect.sh` |
| 2 | Chuẩn bị tầng 2 | UNI2-h + LoRA + head 9 lớp có lớp nền ("v5", 5 fold); đặc trưng Tier66, NuClick, hình thái | `scripts/stage2_classify.sh` |
| 3 | Học đầu-cuối, tạo file nộp | crop 224 px → UNI2-h + LoRA → head v5 → khối hiệu chỉnh; hợp nhất `s'_c = logit s_c + w·(log q_c − TB)`, w = 0,1; top-8 lớp, bỏ trùng 8 px | `scripts/stage3_e2e_submit.sh` |

## Cấu trúc thư mục

```
├── configs/          đường dẫn máy (riva_env.example.sh), kiến trúc RT-DETR-X + P2
├── splits/           fold0..4.csv (ảnh train, chia theo slide), val.csv, folds.json (cùng cách chia, code đọc file này)
├── scripts/          lệnh chạy từng stage; experiments/ là ablation và đo thời gian
├── src/
│   ├── config.py     đường dẫn, 8 lớp, hằng số
│   ├── metric.py     gọi bộ chấm chính thức
│   ├── stage0/       mask, bảng nhân, độ lệch nhãn, chia fold
│   ├── stage1/       rt-detr/, co-detr/, gắn nhãn vào điểm phát hiện
│   ├── stage2/       data_preparation/, stage_2a_uni2h_lora/, stage_2b_morphology/, stage_2c_probability_calibration/
│   ├── stage3/       học đầu-cuối, hợp nhất logit, đóng gói mô hình, tạo file nộp
│   ├── experiments/  các thí nghiệm phụ
│   └── EDA_dataset.ipynb   khảo sát dữ liệu
├── riva_metrics/     bộ chấm điểm của ban tổ chức
├── results/          bảng điểm
└── release/          cách dùng file mô hình đã huấn luyện
```

Các thư mục `data/`, `checkpoints/`, `outputs/`, `logs/` có trên máy nhưng git bỏ qua.

## Cài đặt

1. Môi trường chính:
   ```bash
   conda create -n riva python=3.11 -y && conda activate riva
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # chọn bản CUDA hợp GPU
   pip install -r requirements.txt
   ```
2. Môi trường riêng cho Co-DETR (torch 1.11, mmcv-full 1.6.1; không chạy được trên GPU RTX 50xx):
   ```bash
   bash scripts/setup_top1.sh
   ```
3. Khai báo đường dẫn, rồi sửa file vừa tạo cho đúng máy:
   ```bash
   cp configs/riva_env.example.sh configs/riva_env.sh
   ```

## Dữ liệu và trọng số (tự tải, không kèm trong repo)

| Thứ cần có | Nơi lấy | Biến trong `riva_env.sh` |
|---|---|---|
| Ảnh `images/{train,val,test}/*.png` | cuộc thi RIVA | `RIVA_IMG_DIR` |
| Nhãn `train.csv`, `val.csv` | cuộc thi RIVA | `RIVA_ANN_DIR` |
| Ảnh vòng final | cuộc thi RIVA | `RIVA_FINAL_IMG_DIR` |
| UNI2-h (`pytorch_model.bin`) | [MahmoodLab/UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h), cần xin quyền | `RIVA_UNI2_DIR` |
| Trọng số Co-DETR Track A | [peter-fei/ISBI-RIVA](https://github.com/peter-fei/ISBI-RIVA) | `TOP1_CKPT` (mặc định `~/riva/top1/RIVA_Track_A_codetr_instance.pth`) |
| NuClick (gói MONAI) | MONAI Model Zoo | `BUNDLE` (mặc định `~/riva/monai_bundles`) |

## Chạy

Chạy từ gốc repo. Bước nào có kết quả rồi thì tự bỏ qua.

```bash
mkdir -p logs
bash scripts/run_all_stage.sh 2>&1 | tee logs/run_all.log
```

Chạy thử nhanh stage 3 (vài ảnh, 20 bước): `SMOKE=1 bash scripts/run_e2e.sh`.
Muốn chạy riêng một file `.py`: `source scripts/_common.sh` trước.

| Stage | Thời gian ước lượng |
|---|---|
| 0 | vài phút nếu tải mask có sẵn; 1–2 giờ nếu tự tạo |
| 1 | RT-DETR 6–10 giờ; Co-DETR khoảng 15 phút |
| 2 | 10–14 giờ |
| 3 | 3–4 giờ trên RTX 2080 Ti 11 GB |

File nộp: `$RIVA3_OUT/E2E_T167_FULL_w0.1/results_final.csv` (cột `id, image_filename, x, y, width, height, conf, class`).

## Lưu ý

- Script của bốn stage được sắp xếp lại từ các script đã dùng khi huấn luyện, chưa chạy lại nối tiếp từ stage 0 đến stage 3.
- `splits/` là cách chia mà mô hình đã dùng. `StratifiedGroupKFold` của bản scikit-learn khác có thể chia khác, nên hãy giữ `RIVA_FOLD_MAP` trỏ vào `splits/folds.json`.
- Khác biệt giữa các dòng ablation nhỏ hơn nhiễu (khoảng ±0,008), nên chưa kết luận được thành phần nào của tầng 2 quan trọng hơn.
- Chỉ dùng dữ liệu RIVA để huấn luyện.

## Nguồn

- Co-DETR: [Sense-X/Co-DETR](https://github.com/Sense-X/Co-DETR); config và trọng số Track A của đội jht010312: [peter-fei/ISBI-RIVA](https://github.com/peter-fei/ISBI-RIVA).
- Đặc trưng Tier66: đội Kong, [YanKong0408/Center-DETR](https://github.com/YanKong0408/Center-DETR) (Apache-2.0).
- UNI2-h: [MahmoodLab](https://huggingface.co/MahmoodLab/UNI2-h), chỉ dùng cho nghiên cứu phi thương mại.
- Cellpose-SAM: [MouseLand/cellpose](https://github.com/MouseLand/cellpose). NuClick: MONAI. RT-DETR: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- `riva_metrics/`: bộ chấm điểm của ban tổ chức RIVA.
