# RIVA Track A — mô hình cuối T167 (đầu-cuối, Kaggle final mAP50-95 = 0.22294)

Phát hiện và phân loại nhân tế bào cổ tử cung theo 8 lớp Bethesda trên ảnh phết Pap của **RIVA Cervical Cytology Challenge (ISBI 2026), Track A**.
Điểm chấm: mAP50-95 với box cố định 100 × 100 px. Co-DETR chạy một mình đạt 0.20934; bản cuối 0.22294 (val 0.2504).

## Kiến trúc

Một mô hình đầu-cuối gồm hai tầng. Co-DETR của đội top 1 (jht010312) bị đóng băng; mọi phần còn lại học chung trong một vòng lặp, một optimizer.

| Tầng | Việc | Thành phần | Script |
|---|---|---|---|
| 0 | Chuẩn bị | Mask nhân CellposeSAM → bảng nhân, độ lệch nhãn `b` | `stage0/stage0_prepare.sh` |
| 1 | Định vị nhân | RT-DETR-X + P2 (ảnh train) · Co-DETR top-1 đóng băng (val / test / final): tâm nhân, điểm det, điểm lớp `s_c` | `stage1/stage1_detect.sh` |
| 2 | Chuẩn bị tầng 2 | v5 (UNI2-h + LoRA, MỘT crop 224 px, head 9 lớp có lớp nền, 5 fold) · Tier66 · NuClick · hình thái | `stage2/stage2_classify.sh` |
| 3 | Học đầu-cuối, nộp bài | crop → UNI2-h + LoRA → head v5 → khối hiệu chỉnh (cổng Confidence; nhánh M hình thái so trong ảnh; nhánh R ngữ cảnh ảnh; Δ bị chặn) → loss CE + Confidence + SupCon + KL + CE 9 lớp; hợp nhất `s′_c = logit s_c + w·(log q_c − TB)`, w = 0,1 → top-8, bỏ trùng 8 px | `stage3/stage3_e2e_submit.sh` |

Một file model: `t167_cervix_e2e_w01.pt` (`stage2/t167_model.py predict` chạy từ ảnh ra file nộp).

## Cấu trúc thư mục

```
src/
├─ run_all_stage.sh        ← chạy cả 4 stage
├─ _common.sh              ← đường dẫn, conda, PYTHONPATH
├─ config.py · features.py · geom.py   ← dùng chung (đường dẫn, nhãn, toạ độ hình học, UNI2-h, hình thái, cắt crop)
├─ stage0/  cellpose_masks · t10_nuclei · t11_label_bias
├─ stage1/  stage1_detect.sh · stage1_detect.py · t18_match_nodes.py
│   ├─ rt-detr/  t12 · t13 · rtdetr-x-p2.yaml          (nút ảnh train)
│   └─ co-detr/  setup_top1.sh · infer_codetr · codetr_points · eval_points   (Co-DETR top-1)
├─ stage2/  t62_mslora (v5) · t34_e2e_lora (LoRA) · t123_avg_folds · t76_nodes (nút, z) · morph_stats · t156_advisor (khối hiệu chỉnh)
│           · t167_e2e_train (học đầu-cuối) · t167_model (gói một file) · t161_e2e_model (các khối ghép)
├─ stage3/  stage3_e2e_submit.sh · t51_submit.py (bộ chấm, gộp trùng, tạo dòng nộp) · t92_class_ap.py · nuclick_feats · tier66_kong
└─ experiments/  run_t167_full.sh (train + nộp) · run_t169_all.sh (ablation) · run_t171.sh (thời gian suy luận) · run_t172.sh · t160_fuse.py · ...
riva_metrics/              ← bộ chấm điểm chính thức của RIVA
```
Muốn chạy riêng một file `.py` bằng tay: trước tiên `source src/_common.sh`.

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
   bash src/stage1/co-detr/setup_top1.sh
   ```
   Trọng số của đội top 1 đặt sẵn tại `$TOP1_CKPT` (mặc định `~/riva/top1/RIVA_Track_A_codetr_instance.pth`). Env này dùng torch 1.11 và mmcv-full 1.6.1, **không chạy được trên GPU RTX 50xx**; khi đó `run_top1_det.sh` tự chuyển sang CPU nếu GPU không đủ bộ nhớ trống (rất chậm).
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

Mọi lệnh chạy từ **gốc repo**. Mỗi bước tự bỏ qua nếu đã có kết quả.

```bash
mkdir -p logs
nohup bash src/run_all_stage.sh > logs/run_all.log 2>&1 &
```
Hoặc từng stage: `bash src/stage0/stage0_prepare.sh`, `stage1/stage1_detect.sh`, `stage2/stage2_classify.sh`, `stage3/stage3_e2e_submit.sh`.

| Stage | Thời gian ước lượng |
|---|---|
| 0 | vài phút (tải mask từ Drive); 1–2 giờ nếu tự tạo mask |
| 1 | RT-DETR khoảng 6–10 giờ; Co-DETR khoảng 15 phút (GPU cũ) |
| 2 | khoảng 10–14 giờ |
| 3 | khoảng 3–4 giờ (RTX 2080 Ti 11 GB) |

**File nộp:** `$RIVA3_OUT/E2E_T167_FULL_w0.1/results_final.csv`. Cột: `id, image_filename, x, y, width, height, conf, class`.

## Lưu ý
- **Chưa kiểm chứng:** các script stage 1–3 mới được ghép lại từ các script cũ và chưa chạy lại toàn bộ trên server; cần chạy thử `SMOKE=1` (stage 3) trước.
- **TODO:** file `raw_top1cls.csv` (điểm lớp của Co-DETR, dùng khi train) chưa có script nào trong repo tạo ra.
- **Val của Co-DETR:** Co-DETR top-1 chưa thấy val khi train, nên mAP val so sánh được. Điểm trên ảnh train của Co-DETR bị quá tự tin nên không dùng.
- **Ràng buộc dữ liệu:** chỉ dùng dữ liệu RIVA; trọng số pretrain dùng chung là UNI2-h, COCO (RT-DETR) và checkpoint Co-DETR của đội top 1.

## Nguồn và giấy phép
- Center-DETR / Co-DINO: [YanKong0408/Center-DETR](https://github.com/YanKong0408/Center-DETR) (Apache-2.0), [Sense-X/Co-DETR](https://github.com/Sense-X/Co-DETR). Trọng số Track A thuộc đội Yan Kong.
- UNI2-h: [MahmoodLab](https://huggingface.co/MahmoodLab/UNI2-h). Theo giấy phép của MahmoodLab, chỉ dùng cho nghiên cứu phi thương mại.
- Cellpose-SAM: [MouseLand/cellpose](https://github.com/MouseLand/cellpose).
- RT-DETR: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Bộ chấm điểm: `riva_metrics/` của ban tổ chức RIVA.
