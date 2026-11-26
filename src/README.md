# RIVA Track A — kiến trúc tốt nhất (Kaggle final mAP50-95 = 0.18623)

Phát hiện và phân loại tế bào cổ tử cung theo 8 lớp Bethesda (NILM, ENDO, INFL, ASCUS, LSIL, HSIL, ASCH, SCC) trên ảnh phết Pap của
**RIVA Cervical Cytology Challenge (ISBI 2026), Track A**. Điểm chấm: mAP50-95 với box cố định 100 × 100 px.

![Kiến trúc](architecture.png)

Pipeline gồm 3 stage (cộng một bước chuẩn bị):

| Stage | Việc | Mô hình | Script |
|---|---|---|---|
| 0 | Chuẩn bị (**bắt buộc trước stage 1**) | Mask nhân CellposeSAM (**tự tải từ Google Drive**) → bảng nhân, độ lệch toạ độ nhãn | `stage0/stage0_prepare.sh` |
| **1** | **Phát hiện tế bào** (tâm + điểm det, chưa phân lớp) | **1A** RT-DETR-X + P2 tự train → nút ảnh **train** (để HỌC stage 2) · **1B** Center-DETR (Co-DINO Swin-L, đội Yan Kong) → nút ảnh **val / test / final** (để DỰ ĐOÁN) | `stage1/stage1_detect.py` (gọi qua `stage1_detect.sh`) |
| **2** | **Phân loại từng tế bào** | **v5**: UNI2-h + LoRA, head 9 lớp (8 + nền) · **v6**: head cây HGB trên đặc trưng của v5 + đặc trưng nhân CellposeSAM | `stage2/stage2_classify.sh` |
| **3** | **Hậu xử lý → file nộp** | chỉnh logit τ, gộp trùng, `conf = det^α · p(c) · p_tb^γ`, top-8 lớp, box 100 px | `stage3/stage3_postprocess.sh` |

## Cấu trúc thư mục

```
src/
├─ run_all_stage.sh        ← chạy cả 4 stage (điểm vào duy nhất)
├─ _common.sh              ← đường dẫn, conda, PYTHONPATH (mọi stage dùng chung)
├─ config.py · features.py · geom.py   ← module dùng chung cho mọi stage
├─ riva_env.example.sh · requirements.txt · architecture.png · README.md
├─ stage0/   chuẩn bị          stage0_prepare.sh · cellpose_masks.py · t10_nuclei.py · t11_label_bias.py
├─ stage1/   phát hiện tế bào   stage1_detect.sh · stage1_detect.py · t18_match_nodes.py · README.md (cách chạy, vì sao 2 detector)
│   ├─ rt-detr/   1A (ảnh train + val):   t12_det_data.py · t13_rtdetr.py · rtdetr-x-p2.yaml · t15_fuse.py · t16_refiner.py · t17_refine.py
│   └─ co-detr/   1B (ảnh test / final):  setup_codetr_env.sh · infer_codetr.py · codetr_points.py
├─ stage2/   phân loại          stage2_classify.sh · morph_stats.py · t62_mslora.py (v5) · t90_group_tree.py (v6)
│                               + module phụ: t31_fusion · t32_stage3 · t33_node_feats · t34_e2e_lora · graph_data · t74_gnn_dedup · t76_gnn_context · t93_endo_mask · t123_avg_folds
└─ stage3/   hậu xử lý → nộp    stage3_postprocess.sh · t51_submit.py · t92_class_ap.py
riva_metrics/              ← bộ chấm điểm chính thức của RIVA (ở gốc repo)
```
Muốn chạy riêng một file `.py` bằng tay: trước tiên `source src/_common.sh` (để nạp đường dẫn và `PYTHONPATH`).

## Kết quả

| Phiên bản | Detector | Phân loại | Hậu xử lý | Kaggle final |
|---|---|---|---|---|
| **Tốt nhất** (`DETECTOR=codetr`, mặc định) | Center-DETR (đội Kong) | v5 → v6 | v6 | **0.18623** |
| Tự làm hoàn toàn (`DETECTOR=own`) | RT-DETR tự train | v5 → v6 | v8 | 0.17762 |
| *Center-DETR gốc của đội Kong (cả phân loại của họ)* | | | | *0.18038* |

Bản tốt nhất **chỉ lấy vị trí và điểm det** từ Center-DETR. Xác suất lớp của Co-DINO bị bỏ; phân loại hoàn toàn do v5 → v6 đảm nhiệm, và nhờ đó điểm cao hơn mô hình gốc của đội Kong.

## Chi tiết từng stage

### Stage 1 · Phát hiện tế bào (`stage1_detect.py`, mọi bước trong 1 file)
Bản tốt nhất dùng **hai detector cho hai việc khác nhau**:

| Phần | Detector | Chạy trên | Dùng để |
|---|---|---|---|
| **1A** | RT-DETR-X + P2, tự train trên RIVA train (Ultralytics, khởi tạo COCO, 1 lớp, chỉ augment lật; 600 query, tối đa 500 điểm / ảnh) → gộp trùng → hiệu chỉnh tâm U-Net (tắt bằng `--no_refine`) → `nodes.csv` | ảnh **train** | **học** stage 2: mẫu nền / mẫu dương mềm của v5 và nút train (OOF) của head cây v6 |
| **1B** | Center-DETR ([YanKong0408/Center-DETR](https://github.com/YanKong0408/Center-DETR), Apache-2.0, trọng số Track A `epoch_22.pth`): gộp box mọi lớp có tâm ≤ 8 px thành 1 tế bào, det = conf lớn nhất (khoảng 93 điểm / ảnh) → `nodes_codetr.csv` | ảnh **val / test / final** | **dự đoán**: chỉ lấy vị trí + điểm det, **bỏ** xác suất lớp của Co-DINO |

Co-DETR không được chạy trên ảnh train vì nó đã được đội Kong train trên chính các ảnh này: điểm det trên ảnh train sẽ quá tự tin so với ảnh mới.

### Stage 2 · Phân loại
- **v5** (`t62_mslora.py`):
  - UNI2-h (ViT-H/14) đóng băng, cộng LoRA rank 2 trên Q và V.
  - Đầu vào là crop 224 px quanh tâm.
  - Head có 9 lớp: 8 lớp Bethesda và lớp **nền**. Nhãn mềm theo IoU kiểu VarifocalNet: detection gần GT nhận `q·lớp + (1−q)·nền`, detection xa GT là nền.
  - Train 5 fold, chia theo slide. Mỗi fold chọn bước theo macro-F1 cộng AUC trên fold giữ lại.
  - `p_tb = 1 − p_nền` mã hoá "thói quen gán nhãn" của bác sĩ.
- **v6** (`t90_group_tree.py --cfg flat_allR`):
  - HistGradientBoosting: 300 vòng, độ sâu 3, lr 0.05, lá ≥ 40.
  - Đặc trưng đầu vào gồm 5 nhóm:
    - log p của v5 (10 chiều)
    - PCA64 của z UNI2-h
    - **A**: nhân to gấp mấy lần trung vị nhân của ảnh, và mật độ nhân (5)
    - **B**: hình thái nhân CellposeSAM (7)
    - **R**: z và log p trừ đi mặt bằng của ảnh (73)
  - Head cây học trên OOF train, nên không rò dữ liệu.
  - Xác suất cuối: `p(c, tế bào) = p_tb(v5) · p_cây(c)`.

### Stage 3 · Hậu xử lý (`t51_submit.py`)
`log p'(c) = log p(c) + τ·log tần suất lớp train` (τ = 1) → gộp detection cách nhau ≤ 16 px (trộn xác suất theo det) → `conf(c) = det^1.25 · p(c) · p_tb` → mỗi tế bào ghi 8 dòng (8 lớp) → bỏ trùng cùng lớp trong 8 px → box 100 × 100 → tối đa 100 dòng mỗi lớp mỗi ảnh.

## Cài đặt

**Phần cứng:** GPU ≥ 24 GB VRAM (đã chạy trên RTX 5090 32 GB), RAM ≥ 32 GB, khoảng 100 GB ổ đĩa.

1. **Env chính:**
   ```bash
   conda create -n riva python=3.11 -y && conda activate riva
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # chọn bản CUDA hợp GPU
   pip install -r src/requirements.txt
   ```
2. **UNI2-h:** xin quyền truy cập tại [MahmoodLab/UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h), tải `pytorch_model.bin` vào thư mục `RIVA_UNI2_DIR`.
3. **Env Co-DETR** (chỉ cần cho bản tốt nhất):
   ```bash
   bash src/stage1/co-detr/setup_codetr_env.sh
   ```
   Env này dùng torch 1.11 và mmcv-full 1.6.1, **không chạy được trên GPU RTX 50xx**. Khi đó đặt `CODETR_DEVICE=cpu` (khoảng 55 giây/ảnh).
4. **Đường dẫn:**
   ```bash
   cp src/riva_env.example.sh src/riva_env.sh
   ```
   Sửa đường dẫn dữ liệu RIVA, thư mục làm việc, UNI2-h và `CODETR_HOME` trong file vừa tạo.

**Dữ liệu RIVA** (lấy từ cuộc thi; không kèm trong repo):
```
riva_preliminar/images/{train,val,test}/*.png
riva_preliminar/annotations/{train,val}.csv    # image_filename,x,y,width,height,class
riva_final_evaluation/test/*.png
```

## Chạy

Mọi lệnh chạy từ **gốc repo**. Mỗi bước tự bỏ qua nếu đã có kết quả, nên có thể chạy lại sau khi bị ngắt.

```bash
mkdir -p logs
nohup bash src/run_all_stage.sh > logs/run_all.log 2>&1 &              # bản tốt nhất (Co-DETR)
DETECTOR=own nohup bash src/run_all_stage.sh > logs/own_all.log 2>&1 &  # bản tự làm hoàn toàn
```
Hoặc chạy từng stage:
```bash
bash src/stage0/stage0_prepare.sh
bash src/stage1/stage1_detect.sh          # --part A: chỉ RT-DETR; --part B: chỉ Center-DETR
bash src/stage2/stage2_classify.sh
bash src/stage3/stage3_postprocess.sh     # -> submission_best.csv ở gốc repo
```

| Stage | Thời gian ước lượng (RTX 5090) |
|---|---|
| 0 | vài phút (tải mask từ Drive); khoảng 1–2 giờ nếu tự tạo mask |
| 1A | khoảng 6–10 giờ |
| 1B | khoảng 15 phút (GPU cũ) hoặc khoảng 4 giờ (CPU) |
| 2 | khoảng 10–14 giờ |
| 3 | khoảng 1 phút |

**File nộp:** `submission_best.csv` (hoặc `submission_own_v8.csv` với `DETECTOR=own`). Cột: `id, image_filename, x, y, width, height, conf, class`. Kết quả trung gian nằm trong `$RIVA3_WORK`; bảng và các file `results_*.csv` nằm trong `$RIVA3_OUT/best_v6/`.

## Lưu ý về tái lập kết quả
- **Val của bản Co-DETR bị thổi phồng.** Center-DETR của đội Kong được train trên train + val, nên mAP val in ra ở stage 3 cao hơn thực tế. Chỉ so sánh công bằng bằng điểm Kaggle final.
- **Mask nhân:** stage 0 **tự tải** bộ mask đã dùng cho bài nộp (CellposeSAM fine-tune, 1109 ảnh, 16 MB) từ [Google Drive](https://drive.google.com/file/d/1sv47GlKRMM0b0dK0JFRs9leSCngT6MRg/view?usp=sharing) vào `RIVA_MASK_DIR`, để tái lập đúng kết quả. Có thể tải tay rồi giải nén sao cho có `RIVA_MASK_DIR/{train,val,test_prelim,test_final}/*.npz`. Ảnh nào thiếu mask (hoặc đặt `NO_MASK_DOWNLOAD=1`) sẽ được tạo bằng **Cellpose-SAM công khai** (`cpsam`). Mask này khác bản fine-tune, nên kết quả có thể lệch nhẹ: thay mask bằng SAM công khai từng làm mAP val đổi khoảng .002–.004.
- **Thứ tự stage:** stage 1 cần `label_bias.json` (đổi toạ độ nhãn sang toạ độ hình học), `nuclei.csv` và mask từ stage 0; stage 2 cũng cần mask (đặc trưng hình thái nhân). Thiếu `label_bias.json`, code **không báo lỗi** mà tự coi độ lệch là 0, nên kết quả lệch khoảng 1 px. Vì vậy luôn chạy stage 0 trước.
- **Tính ngẫu nhiên:** seed được cố định, nhưng train trên GPU khác vẫn có thể lệch nhẹ. Sai lệch final trong khoảng ±.005 nằm trong mức nhiễu của bộ test.
- **Ràng buộc dữ liệu:** chỉ dùng dữ liệu RIVA. Các trọng số pretrain dùng chung là UNI2-h, COCO (RT-DETR) và Objects365 / COCO + RIVA (Center-DETR của đội Kong).

## Nguồn và giấy phép
- Center-DETR / Co-DINO: [YanKong0408/Center-DETR](https://github.com/YanKong0408/Center-DETR) (Apache-2.0), [Sense-X/Co-DETR](https://github.com/Sense-X/Co-DETR). Trọng số Track A thuộc đội Yan Kong.
- UNI2-h: [MahmoodLab](https://huggingface.co/MahmoodLab/UNI2-h). Theo giấy phép của MahmoodLab, chỉ dùng cho nghiên cứu phi thương mại.
- Cellpose-SAM: [MouseLand/cellpose](https://github.com/MouseLand/cellpose).
- RT-DETR: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Bộ chấm điểm: `riva_metrics/` của ban tổ chức RIVA.
