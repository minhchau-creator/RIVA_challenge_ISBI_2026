# RIVA Track A, ver9: hợp nhất logit với khối hiệu chỉnh học rời

Phát hiện và phân loại nhân tế bào cổ tử cung theo 8 lớp Bethesda trên ảnh phết Pap của **RIVA Cervical Cytology Challenge (ISBI 2026), Track A**.
Điểm chấm là mAP50-95 với box cố định 100 × 100 px.
Mỗi version là một nhánh; bản tốt nhất ở nhánh `ver10` (final 0,22294).

| Mô hình | mAP val | mAP final (Kaggle) |
|---|---|---|
| Co-DETR chạy một mình | 0,2440 | 0,20934 |
| **ver9 (w = 0,2)** | **0,2500** | **0,22071** |

AP từng lớp, confusion matrix và ablation: [results/bang_diem.txt](results/bang_diem.txt).

## Thay đổi so với ver8

- Tầng 2 không thay nhãn Co-DETR nữa, chỉ cộng thêm ý kiến vào logit.
- Head cây thành khối hiệu chỉnh nơ-ron có nhánh M, nhánh R và cổng Confidence.
- Thêm mask NuClick để tính độ tin cậy.
- Bỏ τ, α, γ và mô hình tính đối tượng.

## Kiến trúc

![Kiến trúc](kien_truc.png)

| Bước | Nội dung |
|---|---|
| 1. Định vị | Co-DETR top 1 đóng băng, giữ cả vị trí và điểm lớp `s_c` |
| 2. Đặc trưng | UNI2-h + LoRA và head v5 của ver4, lưu sẵn |
| 3. Hiệu chỉnh | nhánh M (hình thái Tier66 so trong ảnh) và nhánh R (z, log p tương đối theo ảnh), học rời 5 fold |
| 4. Hợp nhất | `s'_c = logit s_c + w·(log q_c − TB)`, w = 0,2 chọn trên val; top-8 lớp, bỏ trùng 8 px |

## Cấu trúc thư mục

```
├── configs/          riva_env.example.sh (đường dẫn máy)
├── splits/           fold0..4.csv, val.csv, folds.json (cách chia đã dùng); folds_sklearn161.json chỉ cho thí nghiệm SupCon
├── scripts/          stage0_prepare.sh, setup_top1.sh; experiments/ chứa các bước của ver9 và thí nghiệm phụ
├── src/
│   ├── config.py     đường dẫn, 8 lớp, hằng số
│   ├── stage0/       mask, bảng nhân, độ lệch nhãn
│   ├── stage1/       co-detr/, gắn nhãn vào nút
│   ├── stage2/       khối hiệu chỉnh (t156_advisor.py), UNI2-h + LoRA, hình thái
│   ├── stage3/       hậu xử lý, chấm val, tạo file nộp
│   ├── experiments/  t160_fuse.py (hợp nhất logit) và thí nghiệm phụ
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
| NuClick (gói MONAI) | MONAI Model Zoo | `BUNDLE` (mặc định `~/riva/monai_bundles`) |

## Chạy

Chạy từ gốc repo.

```bash
mkdir -p logs
source scripts/_common.sh
SV=ms_bgT1; BUNDLE=${BUNDLE:-$HOME/riva/monai_bundles}
python -u src/stage2/t156_advisor.py prep --save $SV --bundle "$BUNDLE"      # Tier66, NuClick, nhãn Confidence
NAMES=mrel_r_vk bash scripts/experiments/run_t156h.sh                        # huấn luyện khối hiệu chỉnh
TAGS=mrel_r_vk bash scripts/experiments/run_t156h_val.sh                     # dự đoán val / final
python -u src/experiments/t160_fuse.py                                       # hợp nhất logit, tạo file nộp
```

## Lưu ý

- **Cần kết quả của nhánh `ver8` trước:** ver9 dùng lại `nodes.csv`, `nodes_top1.csv`, checkpoint head v5 và các file `pred_MS_bgT1*`. Chạy `scripts/run.sh` ở nhánh `ver8`, rồi đặt `RIVA3_WORK` của ver9 trỏ vào cùng thư mục.
- Mọi biến thể đem nộp có w = 0,1–0,3 đều đạt 0,220–0,221: lợi ích đến từ phép hợp nhất, chưa phân biệt được từng nhánh.
- ver10 gộp các bước huấn luyện rời này thành một.
- Đặt `RIVA_FOLD_MAP` trỏ vào `splits/folds.json` để chia fold đúng như lúc huấn luyện.
- Nhánh này được giữ để tra cứu: chỉ sắp lại thư mục và đường dẫn, thuật toán không đổi, chưa chạy lại từ đầu sau khi sắp.
- Chỉ dùng dữ liệu RIVA để huấn luyện.

## Nguồn

- Co-DETR Track A: đội jht010312, [peter-fei/ISBI-RIVA](https://github.com/peter-fei/ISBI-RIVA); mã nguồn Co-DETR: [Sense-X/Co-DETR](https://github.com/Sense-X/Co-DETR).
- Đặc trưng Tier66: đội Kong, [YanKong0408/Center-DETR](https://github.com/YanKong0408/Center-DETR) (Apache-2.0).
- UNI2-h: [MahmoodLab](https://huggingface.co/MahmoodLab), chỉ dùng cho nghiên cứu phi thương mại.
- Cellpose-SAM: [MouseLand/cellpose](https://github.com/MouseLand/cellpose). NuClick: MONAI.
- `riva_metrics/`: bộ chấm điểm của ban tổ chức RIVA, [LIA-DiTella/RIVA-CCC-ISBI2026](https://github.com/LIA-DiTella/RIVA-CCC-ISBI2026).
