# RIVA Track A, ver7: thay bộ phát hiện bằng Co-DETR của đội Kong

Phát hiện và phân loại nhân tế bào cổ tử cung theo 8 lớp Bethesda trên ảnh phết Pap của **RIVA Cervical Cytology Challenge (ISBI 2026), Track A**.
Điểm chấm là mAP50-95 với box cố định 100 × 100 px.
Mỗi version là một nhánh; bản tốt nhất ở nhánh `ver10` (final 0,22294).

| Mô hình | mAP val | mAP final (Kaggle) |
|---|---|---|
| HGB, chạy 1 lần | 0,2606 (*) | 0,18623 |
| **ver7 (LightGBM 5 seed)** | **0,2630 (*)** | **0,18224** |

AP từng lớp, confusion matrix và ablation: [results/bang_diem.txt](results/bang_diem.txt).

## Thay đổi so với ver6

- RT-DETR thành Co-DETR (Swin-L) của đội Kong, đóng băng, chỉ lấy vị trí và điểm phát hiện.
- HGB thành LightGBM, trung bình 5 seed của cùng một mô hình.
- Bỏ số mũ từng lớp của ver6, quay về hậu xử lý của ver5.

## Kiến trúc

![Kiến trúc](kien_truc.png)

| Bước | Nội dung |
|---|---|
| 0. Chuẩn bị | mask CellposeSAM, bảng nhân, độ lệch nhãn |
| 1. Định vị | RT-DETR-X + P2 (ảnh train); Co-DETR của đội Kong (val / test / final) |
| 2. Phân loại | UNI2-h + LoRA, head v5, head cây |
| 3. Hậu xử lý | gộp nút 16 px, ghi top-8 lớp, bỏ trùng 8 px, τ = 1 |

## Cấu trúc thư mục

```
├── configs/          riva_env.example.sh (đường dẫn máy), rtdetr-x-p2.yaml
├── splits/           fold0..4.csv, val.csv, folds.json (cách chia đã dùng); folds_sklearn161.json chỉ cho thí nghiệm SupCon
├── scripts/          run_all.sh và stage0…stage3; codetr/, ablation_study/ cho thí nghiệm phụ
├── src/
│   ├── config.py     đường dẫn, 8 lớp, hằng số
│   ├── t10–t76       các bước chính (như ver5)
│   ├── stages/       stage 0 và stage 1
│   ├── codetr/       chạy Co-DETR, đổi box thành điểm
│   ├── ablation_study/     head cây (t90_group_tree.py) và thí nghiệm phụ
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
bash scripts/setup_codetr_env.sh                        # môi trường riêng cho Co-DETR (torch 1.11)
```

## Dữ liệu và trọng số (tự tải, không kèm trong repo)

| Thứ cần có | Nơi lấy | Biến môi trường |
|---|---|---|
| Ảnh `images/{train,val,test}/*.png` | cuộc thi RIVA | `RIVA_IMG_DIR` |
| Nhãn `train.csv`, `val.csv` | cuộc thi RIVA | `RIVA_ANN_DIR` |
| Ảnh vòng final | cuộc thi RIVA | `RIVA_FINAL_IMG_DIR` |
| UNI2-h (`pytorch_model.bin`) | [MahmoodLab/UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h), cần xin quyền | `RIVA_UNI2_DIR` |
| Co-DETR Track A của đội Kong | [yankon0408/ISBI-2026-RIVA-track-A](https://huggingface.co/yankon0408/ISBI-2026-RIVA-track-A), `scripts/setup_codetr_env.sh` tự tải | `CODETR_HOME` |

## Chạy

Chạy từ gốc repo. Bước nào có kết quả rồi thì tự bỏ qua.

```bash
mkdir -p logs
bash scripts/run_all.sh 2>&1 | tee logs/run_all.log                       # đến bản HGB, 1 lần chạy
source scripts/_common.sh
ENGINES=lgbm bash scripts/ablation_study/exp_seeds.sh 2>&1 | tee logs/seeds.log   # bản LightGBM 5 seed (0,18224)
```

## Lưu ý

- (*) Val bị thổi phồng: Co-DETR của đội Kong đã học cả ảnh val, nên không so được với các version khác.
- Lần chạy 0,18623 không lặp lại được (chạy lại trên máy khác: 0,17831), nên lấy 0,18224.
- `DETECTOR=own bash scripts/run_all.sh` chạy bản dùng RT-DETR với hậu xử lý của ver6.
- `splits/` là cách chia fold đã dùng (scikit-learn 1.9). Code tự chia lại bằng `StratifiedGroupKFold`; bản scikit-learn khác có thể chia khác.
- Nhánh này được giữ để tra cứu: chỉ sắp lại thư mục và đường dẫn, thuật toán không đổi, chưa chạy lại từ đầu sau khi sắp.
- Chỉ dùng dữ liệu RIVA để huấn luyện.

## Nguồn

- Co-DETR Track A: đội Kong, [YanKong0408/Center-DETR](https://github.com/YanKong0408/Center-DETR) (Apache-2.0).
- UNI2-h: [MahmoodLab](https://huggingface.co/MahmoodLab), chỉ dùng cho nghiên cứu phi thương mại.
- RT-DETR: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Cellpose-SAM: [MouseLand/cellpose](https://github.com/MouseLand/cellpose).
- `riva_metrics/`: bộ chấm điểm của ban tổ chức RIVA, [LIA-DiTella/RIVA-CCC-ISBI2026](https://github.com/LIA-DiTella/RIVA-CCC-ISBI2026).
