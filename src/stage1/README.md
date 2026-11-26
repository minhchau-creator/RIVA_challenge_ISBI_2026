# Stage 1 · Phát hiện tế bào

Tìm **tâm tế bào + điểm det** (chưa phân lớp) trên mỗi ảnh. Bản tốt nhất (final 0.18623) dùng **hai detector cho hai việc khác nhau**.

```
stage1/
├─ stage1_detect.sh      ← chạy stage 1 (gọi stage1_detect.py)
├─ stage1_detect.py      ← điều phối: 1A (RT-DETR) rồi 1B (Co-DETR), mỗi bước tự bỏ qua nếu đã có kết quả
├─ t18_match_nodes.py    ← dùng chung cho cả hai: điểm tế bào -> "nút" + ghép nhãn GT (stage 2 cũng import)
├─ rt-detr/              ← 1A · RT-DETR tự train
│   ├─ t12_det_data.py     dữ liệu detector (box 1 lớp quanh mỗi điểm GT, định dạng YOLO)
│   ├─ t13_rtdetr.py       init từ COCO / train / predict
│   ├─ rtdetr-x-p2.yaml    kiến trúc RT-DETR-X + tầng P2 (stride 4)
│   ├─ t15_fuse.py         gộp điểm trùng (<= 12 px)
│   ├─ t16_refiner.py      train bộ hiệu chỉnh tâm (U-Net)
│   └─ t17_refine.py       hiệu chỉnh tâm -> cells.csv
└─ co-detr/              ← 1B · Center-DETR (Co-DINO Swin-L) của đội Yan Kong
    ├─ setup_codetr_env.sh  tạo env conda riêng + tải checkpoint
    ├─ infer_codetr.py      suy luận -> box theo lớp
    └─ codetr_points.py     box -> điểm tế bào (gộp <= 8 px, det = conf lớn nhất)
```

## Vì sao cần cả hai detector

| | **RT-DETR** (`rt-detr/`) | **Co-DETR** (`co-detr/`) |
|---|---|---|
| Trọng số | **Tự train** trên RIVA **train**; val dùng để chọn checkpoint / đánh giá | **Checkpoint có sẵn** của tác giả: [`epoch_22.pth`](https://huggingface.co/yankon0408/ISBI-2026-RIVA-track-A) ([repo Center-DETR](https://github.com/YanKong0408/Center-DETR), Apache-2.0) |
| Đã thấy dữ liệu nào khi train | chỉ ảnh **train** | ảnh **train + val** (tác giả gộp khi train bản nộp) |
| Chạy trên | train, val, test, final | **test, final** (để nộp) |
| Ra | `nodes.csv` (mọi split) | `nodes_codetr.csv` |
| Dùng để | **học stage 2**: mẫu nền / mẫu dương mềm của v5 và nút train (OOF) của head cây v6. Kết quả trên **val là đánh giá sạch** | **dự đoán** file nộp: chỉ lấy vị trí + điểm det, bỏ xác suất lớp của Co-DINO |

- **RT-DETR** do mình train, chỉ trên tập train, nên chạy được trên **val** (đo đạc khách quan) và **test**.
- **Co-DETR** dùng checkpoint mà tác giả **đã train trên cả train và val**:
  - Chỉ nên dùng cho **test / final**.
  - Không chạy trên ảnh train: điểm det sẽ quá tự tin so với ảnh mới, nên không dùng để học stage 2 được.
  - Script vẫn chạy nó trên **val**, để stage 3 có số liệu in ra. Nhưng mAP val của bản Co-DETR **bị thổi phồng**, không phải đánh giá thật. Chỉ tin điểm Kaggle final.

## Cách chạy

Chạy từ **gốc repo**, sau khi đã tạo `src/riva_env.sh` (xem `src/README.md`).

```bash
# 0) (một lần) env riêng cho Co-DETR + tải checkpoint ~2.8 GB
bash src/stage1/co-detr/setup_codetr_env.sh

# 1) chạy cả 1A + 1B
nohup bash src/stage1/stage1_detect.sh > logs/stage1.log 2>&1 &

# chỉ RT-DETR (1A)              chỉ Co-DETR (1B)                  Co-DETR trên CPU (GPU RTX 50xx)
bash src/stage1/stage1_detect.sh --part A
bash src/stage1/stage1_detect.sh --part B
CODETR_DEVICE=cpu bash src/stage1/stage1_detect.sh --part B
# bỏ bước hiệu chỉnh tâm U-Net của RT-DETR:  --no_refine
```

| Bước | Ra (trong `$RIVA3_WORK`) | Thời gian ước lượng |
|---|---|---|
| 1A RT-DETR: dữ liệu → train → predict → gộp → hiệu chỉnh tâm → nút | `raw_rtdetr_x_nbs16.csv`, `fused.csv`, `cells.csv`, **`nodes.csv`** | khoảng 6–10 giờ GPU |
| 1B Co-DETR: suy luận → điểm → nút | `codetr_raw.csv`, `cells_codetr.csv`, **`nodes_codetr.csv`** | khoảng 15 phút (GPU đời cũ) / khoảng 4 giờ CPU |

**Lưu ý:** env Co-DETR dùng torch 1.11 + mmcv-full 1.6.1, **không chạy được GPU RTX 50xx** (sm_120). Với GPU này, đặt `CODETR_DEVICE=cpu` (khoảng 55 giây/ảnh).
