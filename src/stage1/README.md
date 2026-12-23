# Stage 1 · Phát hiện tế bào

Tìm **tâm tế bào + điểm det** (chưa phân lớp) trên mỗi ảnh. Tầng 1 của mô hình cuối (T167) có hai nhánh, mỗi nhánh phục vụ một tập ảnh khác nhau.

```
stage1/
├─ stage1_detect.sh      ← chạy cả stage 1: 1A rồi 1B
├─ stage1_detect.py      ← điều phối 1A (RT-DETR); mỗi bước tự bỏ qua nếu đã có kết quả
├─ t18_match_nodes.py    ← dùng chung cho cả hai: điểm tế bào -> "nút" + ghép nhãn GT (stage 2 cũng import)
├─ rt-detr/              ← 1A · RT-DETR tự train
│   ├─ t12_det_data.py     dữ liệu detector (box 1 lớp quanh mỗi điểm GT, định dạng YOLO)
│   ├─ t13_rtdetr.py       init từ COCO / train / predict / filter (bỏ điểm score < 0,001, đổi tên cột -> fused.csv)
│   └─ rtdetr-x-p2.yaml    kiến trúc RT-DETR-X + tầng P2 (stride 4)
└─ co-detr/              ← 1B · Co-DETR top 1 (đội jht010312), đóng băng
    ├─ setup_top1.sh        tạo env conda riêng (torch 1.11 + mmcv-full 1.6.1) + tải config
    ├─ infer_codetr.py      suy luận -> box theo lớp
    ├─ codetr_points.py     box -> điểm tế bào (gộp <= 8 px, det = conf lớn nhất)
    └─ eval_points.py       chấm riêng detector (AP không phân lớp, recall@15)
```

## Vì sao có hai detector

| | **RT-DETR** (`rt-detr/`) | **Co-DETR top 1** (`co-detr/`) |
|---|---|---|
| Trọng số | **Tự train** trên RIVA **train**; val dùng để chọn checkpoint | **Checkpoint có sẵn** của đội top 1 track A (repo peter-fei/ISBI-RIVA), train trên ảnh train |
| Chạy trên | train, val, test, final | val, test, final |
| Ra | `nodes.csv` | `nodes_top1.csv` |
| Dùng để | **học tầng 2**: mẫu nền / mẫu dương mềm của v5 và nút train (OOF) | **dự đoán** và nộp bài: lấy vị trí nút + điểm det + điểm lớp s_c |

Co-DETR không chạy trên ảnh train vì nó đã được train trên chính các ảnh đó: điểm det trên train sẽ quá tự tin, không dùng để học tầng 2 được.

## Cách chạy

Chạy từ **gốc repo**, sau khi đã tạo `src/riva_env.sh` (xem `src/README.md`).

```bash
# 0) (một lần) env riêng cho Co-DETR top 1; đặt sẵn trọng số tại $TOP1_CKPT (mặc định ~/riva/top1/RIVA_Track_A_codetr_instance.pth)
bash src/stage1/co-detr/setup_top1.sh

# 1) chạy cả 1A + 1B
nohup bash src/stage1/stage1_detect.sh > logs/stage1.log 2>&1 &

# chỉ 1A (RT-DETR, ảnh train)        chỉ 1B (Co-DETR top 1, val / test / final)
python -u src/stage1/stage1_detect.py
bash src/experiments/run_top1_det.sh
```

| Bước | Ra (trong `$RIVA3_WORK`) |
|---|---|
| 1A RT-DETR: dữ liệu → train → predict → lọc điểm yếu → nút | `raw_rtdetr_x_nbs16.csv`, `fused.csv`, **`nodes.csv`** |
| 1B Co-DETR: suy luận → điểm → nút → chấm detector | `top1_raw.csv`, `cells_top1.csv`, **`nodes_top1.csv`** |

**Lưu ý:** env Co-DETR dùng torch 1.11 + mmcv-full 1.6.1, **không chạy được GPU RTX 50xx** (sm_120). `run_top1_det.sh` mặc định chạy `cuda:0`; với GPU đó phải đổi dòng `DEV=cuda:0` thành `DEV=cpu` (rất chậm).
