# Giải thích ver1: mạng đồ thị GNN trên đồ thị nhân

Mọi con số trong file này lấy từ log và file kết quả của ver1 (nguồn ghi ở cuối mỗi mục).
Đoạn mã trích đã rút gọn; bản đầy đủ nằm ở file `.py` ghi kèm.

**Ý tưởng.** Bác sĩ không đọc từng nhân riêng lẻ mà nhìn cả các nhân xung quanh.
Ver1 coi mỗi nhân là một nút, nối nó với 8 nhân gần nhất, rồi dùng GNN để các nút trao đổi thông tin trước khi gán nhãn.

---

# 1. Sơ đồ kiến trúc

![Kiến trúc ver1](kien_truc.png)

Ver1 gồm **bốn mạng**, trong đó ba mạng được huấn luyện lần lượt, không học chung:

| Mạng | Trạng thái | Số tham số học |
|---|---|---|
| RT-DETR-L | tinh chỉnh từ trọng số COCO | 32,8 triệu |
| UNI (ViT-L/16) | đóng băng | 0 |
| Giai đoạn 1: cross-attention | huấn luyện từ đầu | 0,89 triệu × 5 fold |
| Giai đoạn 2: GATv2 | huấn luyện từ đầu | 0,73 triệu × 5 fold |

StainNet là mạng thứ năm, rất nhỏ (3 lớp tích chập 1×1), cũng đóng băng.

---

# 2. Dữ liệu

## 2.1. Số lượng và cách chia

| Tập | Ảnh | Slide | Nhân có nhãn | Dùng để |
|---|---|---|---|---|
| Train | 828 | 100 | 13.267 | huấn luyện, chia tiếp thành 5 fold |
| Val | 131 | 11 | 2.682 | đánh giá (hold-out) |
| Test sơ bộ | 81 | 7 | không công bố nhãn | không dùng ở ver1 |
| Final | 69 | 6 | không công bố nhãn | nộp Kaggle (ver1 chưa nộp) |

Train và val là cách chia có sẵn của ban tổ chức. Mọi ảnh đều 1024 × 1024.

| Lớp | id | Train | Val |
|---|---|---|---|
| NILM | 0 | 3.821 | 773 |
| ENDO | 1 | 668 | 135 |
| INFL | 2 | 4.360 | 902 |
| ASC-US | 3 | 207 | 37 |
| LSIL | 4 | 1.581 | 318 |
| HSIL | 5 | 1.232 | 241 |
| ASC-H | 6 | 316 | 56 |
| SCC | 7 | 1.082 | 220 |

Dữ liệu rất lệch: INFL nhiều gấp khoảng 21 lần ASC-US.

**Năm fold trong train**, chia theo slide:

| Fold | Ảnh | Slide | Nút (mọi phát hiện) | Nút có nhãn |
|---|---|---|---|---|
| 0 | 165 | 20 | 28.443 | 2.626 |
| 1 | 171 | 19 | 28.873 | 2.575 |
| 2 | 159 | 20 | 27.751 | 2.628 |
| 3 | 176 | 20 | 28.043 | 2.614 |
| 4 | 157 | 21 | 25.836 | 2.824 |
| Val (fold = −1) | 131 | 11 | 26.089 | 2.682 |

## 2.2. Định dạng từng file

**Nhãn gốc** `annotations/train.csv`, mỗi dòng một nhân. (x, y) là **tâm** nhân, box luôn 100 × 100:

```
image_filename,x,y,width,height,class_name,class
LSIL_45_3.png,1000.5496,526.3308,100,100,ASCUS,3
```

Tên ảnh có dạng `<slide>_<số thứ tự>.png`: ảnh `LSIL_45_3.png` thuộc slide `LSIL_45`.
Chữ LSIL trong tên **không phải** nhãn của mọi nhân trong ảnh, dòng trên là một nhân ASC-US.

**Nhãn cho detector** (định dạng YOLO), mỗi ảnh một file `.txt`; tọa độ chia cho 1024, chỉ có lớp 0 = "cell":

```
0 0.977099 0.513995 0.045802 0.045802
```

Nhân này cách mép phải 23,5 px, nên box được thu nhỏ đối xứng (46,9 px thay vì 100) để tâm vẫn đúng.

**Kết quả detector** `detections.csv`:

```
image_filename,x,y,det_score
ASCH_1_1.png,625.7924,826.3129,0.8586
```

**Bảng nút** `nodes.csv` (165.035 dòng), file trung tâm của ver1:

```
node_id,image_filename,split,fold,x,y,det_score,y_label,source
0,ASCH_1_1.png,train,0,625.7924,826.3129,0.8586,0,det
282,ASCH_1_1.png,train,0,816.9739,937.1826,1.0,0,gt_added
```

- `y_label` = 0…7 là lớp; **−1** là phát hiện không khớp nhân nào có nhãn.
- `source` = `det` (detector tìm ra) hoặc `gt_added` (detector bỏ sót, thêm từ nhãn).
- 164.480 nút do detector, 555 nút thêm từ nhãn; 149.086 nút (90,3%) có `y_label = −1`.

**Đặc trưng đã lưu:**

| File | Mảng | Kích thước |
|---|---|---|
| `stage1_tokens/narrow_tok.npy`, `wide_tok.npy` | token UNI của vùng 100 và 300 px | (24.286, 49, 1024) mỗi file, float16 |
| `node_feats/<ảnh>.npz` | `xy` | (N, 2) |
| | `emb` = vector CLS vùng 100 px | (N, V, 1024) |
| | `prob` = xác suất giai đoạn 1 | (N, V, 8) |
| | `y_label`, `det_score`, `source`, `fold` | (N,) |

N là số nút của ảnh (trung bình khoảng 199 ở val). V là số biến thể lật/xoay đã lưu, mặc định 1.

**File nộp** (thêm cột `id` khi nộp Kaggle):

```
image_filename,x,y,width,height,conf,class
HSIL_14_1.png,453.94818,726.16376,100,100,0.4754,0
```

---

# 3. Từng khối: vai trò, đầu vào/ra, thuật toán

## 3.1. RT-DETR-L: định vị nhân (`s02_detector.py`)

- **Vai trò:** tìm tâm mọi nhân. Không phân loại, chỉ có một lớp "cell".
- **Vào:** ảnh gốc 1024 × 1024 × 3 (**chưa** qua StainNet). **Ra:** tối đa 300 tâm (x, y) kèm `det_score`, giữ điểm ≥ 0,05.
- **Thuật toán:** CNN trích đặc trưng nhiều tỉ lệ → encoder → chọn 300 truy vấn → decoder dự đoán box và điểm. Không dùng NMS.
- **Vì sao ngưỡng thấp 0,05:** thà thừa còn hơn sót, vì nhân đã sót thì các bước sau không cứu được.

## 3.2. Ghép Hungarian (`s03_match_gt.py`)

- **Vai trò:** detector chỉ cho tọa độ, bước này gán nhãn lớp cho từng phát hiện để có dữ liệu huấn luyện. **Không chạy khi suy luận** trên ảnh mới.
- **Vào:** tâm phát hiện và tâm nhãn của một ảnh. **Ra:** các dòng của `nodes.csv`.
- **Thuật toán:** tìm cách ghép một-một có tổng khoảng cách nhỏ nhất, cặp xa hơn 15 px bị cấm (chi phí 10⁶):

```python
cost = np.where(dist <= MATCH_PX, dist, 1e6)      # MATCH_PX = 15
gi, di = linear_sum_assignment(cost)
```

Ở val, 2.543 trên 2.682 nhân được ghép, 139 nhân bị sót.

## 3.3. StainNet và cắt vùng (`s01_preprocess.py`, `s04_crops.py`)

- **Vai trò:** StainNet đưa màu các ảnh về gần nhau; hai vùng cắt cho hai mức nhìn: 100 px là nhân, 300 px là ngữ cảnh.
- **Vào:** ảnh gốc và các tâm. **Ra:** N vùng 100 × 100 và N vùng 300 × 300, đều đưa về 224 × 224; kèm mặt nạ cho biết phần nào nằm ngoài ảnh.
- **Thuật toán:** StainNet là ba lớp tích chập 1 × 1, đổi màu từng pixel độc lập nên không làm thay đổi hình dạng. Phần vượt mép ảnh được tô trắng.

## 3.4. UNI đóng băng (`s05_backbone.py`)

- **Vai trò:** biến ảnh thành vector đặc trưng.
- **Vào:** vùng cắt 224 × 224 × 3. **Ra:** một vector CLS 1024 chiều và 14 × 14 token, lấy trung bình về 7 × 7 = 49 token × 1024 chiều.
- **Vì sao đóng băng:** 13 nghìn nhân là quá ít để huấn luyện một ViT-L từ đầu; đóng băng còn cho phép tính token một lần rồi dùng lại.

## 3.5. Giai đoạn 1: cross-attention (`s07_stage1_encoder.py`)

- **Vai trò:** bộ phân loại từng nhân, kết hợp chi tiết nhân với ngữ cảnh.
- **Vào:** 49 token vùng hẹp và 49 token vùng rộng. **Ra:** xác suất 8 lớp.
- **Thuật toán:** token nhân làm câu hỏi (Q), token ngữ cảnh làm khóa và giá trị (K, V):

```python
q  = self.pn(tn) + self.pos_n                      # 49 x 1024 -> 49 x 256
kv = self.pw(tw) + self.pos_w
o, _ = self.attn(q, kv, kv, key_padding_mask=~wvalid)    # 8 đầu, bỏ token ngoài ảnh
h = self.norm(q + o)
z = trung bình h trên các token hợp lệ             # 256 chiều
logits = self.head(z)                              # -> 8 lớp
```

## 3.6. Đồ thị nhân (`s08_node_features.py`, `s09_graph.py`)

- **Vai trò:** mô tả quan hệ không gian giữa các nhân trong một ảnh.
- **Vào:** tâm, vector CLS và xác suất giai đoạn 1 của N nút.
- **Ra:**
  - đặc trưng nút `x`: (N, 1032) = 1024 (CLS) + 8 (xác suất);
  - hàng xóm `nbr`: (N, 8), chỉ số 8 nút gần nhất;
  - đặc trưng cạnh `ef`: (N, 8, 3) = [khoảng cách/100, hướng dx, hướng dy].
- Mọi phát hiện đều vào đồ thị, kể cả nút −1. Đồ thị không nối các ảnh với nhau.

## 3.7. Giai đoạn 2: GNN (`s10_gnn_models.py`)

- **Vai trò:** cập nhật mỗi nút bằng thông tin của 8 hàng xóm rồi phân loại lại.
- **Vào:** đồ thị một ảnh. **Ra:** logit (N, 8).
- **Khung chung:** Linear 1032 → 256, hai lớp GNN có kết nối tắt, rồi MLP 256 → 8.

| Biến thể | Cách gộp hàng xóm |
|---|---|
| none | không gộp (mốc so sánh) |
| GCN | trung bình cả nút và hàng xóm |
| GraphSAGE | nối đặc trưng nút với trung bình hàng xóm |
| **GATv2** | trung bình có trọng số, trọng số học được và phụ thuộc cả khoảng cách, hướng |
| EdgeConv | MLP trên hiệu đặc trưng, lấy giá trị lớn nhất |

Lõi của GATv2, 4 đầu chú ý:

```python
score = (F.leaky_relu(s + t + e, 0.2) * self.a).sum(-1)   # nút + hàng xóm + cạnh
alpha = torch.softmax(score, dim=1)                       # trọng số từng hàng xóm
h_moi = (alpha * v).sum(1)
```

## 3.8. Hậu xử lý (`s12_postprocess.py`)

- **Vào:** logit và `det_score`. **Ra:** file nộp.
- `conf = det_score × p(lớp)`, giữ lớp cao nhất của mỗi nút, bỏ dòng có conf < 0,05.

## 3.9. Ví dụ xuyên suốt một nhân (ảnh val `HSIL_14_1.png`)

1. RT-DETR tìm ra tâm (453,95; 726,16), `det_score` = 0,8403.
2. Nhãn gần nhất: NILM tại (450,19; 723,10), cách 4,85 px ≤ 15 px, nên ghép và `y_label = 0`.
3. Ảnh này có 161 nút nhưng chỉ 16 nhân có nhãn. Hàng xóm gần nhất cách 4,7 px, tức gần như chắc là phát hiện trùng của cùng một nhân; hai hàng xóm tiếp theo cách 262,7 và 264,3 px.
4. GATv2 (trung bình 5 fold) cho p(NILM) = 0,5657; p(INFL) = 0,4324; các lớp khác gần 0.
5. conf = 0,8403 × 0,5657 = **0,4754**, ghi một dòng lớp 0 vào file nộp.

---

# 4. Quá trình huấn luyện

Thứ tự: detector → ghép nhãn → trích token → giai đoạn 1 (5 fold) → đặc trưng nút → giai đoạn 2 (5 fold).

## 4.1. Siêu tham số

| | RT-DETR-L | Giai đoạn 1 | Giai đoạn 2 |
|---|---|---|---|
| Khởi tạo | COCO | ngẫu nhiên | ngẫu nhiên |
| Epoch | tối đa 50, dừng ở 20, dùng epoch 10 | 8 (200 batch/epoch) | 30 |
| Batch | 16 ảnh | 64 nhân = 8 nhân × 8 lớp | 1 ảnh = 1 đồ thị, cộng dồn gradient 4 ảnh |
| Bộ tối ưu | AdamW, lr 0,002 | AdamW, lr 3·10⁻⁴, OneCycle | AdamW, lr 10⁻³ |
| Weight decay | 5·10⁻⁴ | 10⁻² | 10⁻² |
| Loss | GIoU + L1 + phân loại | focal, γ = 2 | focal γ = 2, có trọng số lớp |
| Dropout | – | 0,1 và 0,3 | 0,2 |
| Dừng sớm | 10 epoch không tăng trên val | không | không |
| Tăng cường | lật ngang, co giãn, dịch, HSV, mosaic (mặc định Ultralytics) | 8 phép lật/xoay cho lớp hiếm | không |
| Seed | 0 | 0 + fold | 0 + fold |

Focal loss giảm trọng số của mẫu dễ: `L = −(1 − p)² · log p`, với p là xác suất của lớp đúng.

## 4.2. Mã huấn luyện chính

**Giai đoạn 1.** Fold f bị giữ lại, mô hình học trên 4 fold kia:

```python
tr = idx[(idx.split == "train") & (idx.fold != f)]
va = idx[(idx.fold == f) & (idx.variant == 0)]
sampler = BalancedBatchSampler(tr.label, n_per_class=8, n_batches=200)
for b in sampler:
    loss = focal_loss(model(tn, tw, nv, wv)[1], y)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
```

**Giai đoạn 2.** Mỗi bước là một ảnh:

```python
tr = [m for m in meta if m["fold"] not in (f, -1)]             # bỏ fold f VÀ bỏ val
m = tr[rng.choice(len(tr), p=w)]                               # ảnh nhiều lớp hiếm được chọn nhiều hơn
logits = net(x, nbr, nmask, ef)                                # mọi nút đều tham gia đồ thị
keep = (y >= 0) & ~((y == NILM_ID) & (rand > 0.25))            # loss: chỉ nút có nhãn, giữ 25% NILM
loss = weighted_focal(logits[keep], y[keep], cw) / 4
```

**Ba cách chống lệch lớp:** batch cân bằng ở giai đoạn 1; tăng cường 8 biến thể cho lớp có dưới 1.000 mẫu train (ENDO, ASC-US, ASC-H); chọn ảnh có trọng số và trọng số lớp tỉ lệ n^(−0,5) ở giai đoạn 2.

## 4.3. Đồ thị hàm loss

![Đồ thị huấn luyện](results/do_thi_huan_luyen.png)

Vẽ từ log gốc bằng `s25_plot_training.py`. Log giai đoạn 2 chỉ ghi 5 mốc epoch.

- **(a), (b)** Loss detector vẫn giảm đến epoch 20 nhưng mAP val cao nhất ở epoch 10 rồi dao động, nên lấy epoch 10.
- **(c)** Loss giai đoạn 1 giảm từ 1,273 xuống 0,124, năm fold gần như trùng nhau.
- **(d)** Loss giai đoạn 2 giảm từ 0,802 (epoch 6) xuống 0,190 (epoch 30).
- **Quá khớp rõ:** loss train rất thấp nhưng macro-F1 trên ảnh chưa thấy chỉ khoảng 0,30. Log không ghi loss trên fold giữ lại, nên không vẽ được đường này.

## 4.4. Những gì đã thử

Ver1 **không** dò siêu tham số một cách hệ thống; lr, số epoch, số đầu chú ý, k = 8 đều đặt tay. Những thứ đã so sánh:

| Thử nghiệm | OOF macro-F1 | Hold-out macro-F1 |
|---|---|---|
| Giai đoạn 1, chưa có đồ thị | 0,299 | **0,338** |
| none | 0,266 | 0,309 |
| GCN | 0,266 | 0,326 |
| GraphSAGE | 0,270 | 0,317 |
| **GATv2** | **0,280** | 0,337 |
| EdgeConv | 0,268 | 0,333 |

GATv2 được chọn vì cao nhất trên **OOF** (dự đoán trên fold giữ lại trong train), không phải vì điểm val.
Việc cộng thêm log 4 cho NILM cũng đã thử và bỏ, vì làm macro-F1 giảm (hold-out 0,309 → 0,299).

---

# 5. Quá trình thử nghiệm

## 5.1. Đưa mẫu vào thế nào

```
ảnh val -> RT-DETR (điểm >= 0,05) -> StainNet, cắt 100 và 300 px -> UNI
        -> 5 mô hình giai đoạn 1, lấy trung bình XÁC SUẤT
        -> đồ thị k = 8
        -> 5 mô hình GATv2, lấy trung bình LOGIT -> softmax
        -> conf = det × p -> file dự đoán -> bộ chấm chính thức
```

Từng ảnh đi qua độc lập, theo thứ tự tên, không xáo trộn, không tăng cường. Mô hình ở chế độ `eval()` (tắt dropout) và `no_grad()` (không học).
Mã: `s23_val_final.py` (suy luận), `s24_score_submit.py` (chấm điểm và ghi file nộp).

```python
pr = torch.stack([F.softmax(m(tn, tw, NV, WV)[1], -1) for m in enc]).mean(0)
lg = torch.stack([n(x, *g3) for n in nets["gatv2"]]).mean(0)
```

## 5.2. Độ đo

| Độ đo | Đo gì | Cách tính |
|---|---|---|
| **mAP50-95** | toàn hệ thống, độ đo của cuộc thi | AP từng lớp ở 10 ngưỡng IoU 0,50…0,95, rồi lấy trung bình |
| Macro-F1 | chỉ phần phân loại | F1 từng lớp trên các nút có nhãn, trung bình đều 8 lớp |
| Accuracy | chỉ phần phân loại | tỉ lệ nút gán đúng lớp |
| P / R / F1 toàn tuyến | phát hiện + phân loại | đúng khi cùng lớp và IoU ≥ 0,5 |

Macro-F1 cao không kéo theo mAP cao: macro-F1 bỏ qua các phát hiện thừa, còn mAP phạt chúng. Mà 90% phát hiện của ver1 không khớp nhãn nào.

## 5.3. Kết quả trên val (131 ảnh)

| GATv2 | mAP50-95 | AP50 | AP75 |
|---|---|---|---|
| **Đúng thiết kế, 1 lớp mỗi nút** | **0,0853** | 0,1212 | 0,0952 |
| Ghi cả 8 lớp mỗi nút (chỉ để so với ver sau) | 0,1287 | 0,1823 | 0,1452 |

Phân loại: macro-F1 0,337; accuracy 0,477. Toàn tuyến: P 0,335; R 0,365; F1 0,349.
Bảng từng lớp và confusion matrix nằm trong `thong_tin.txt`. **Final: chưa nộp.**

---

# 6. Chống rò rỉ dữ liệu (leakage)

Rò rỉ là khi thông tin của tập đánh giá lọt vào huấn luyện, khiến điểm đẹp hơn thực tế.

## 6.1. Các lớp bảo vệ

**1. Chia theo slide, không chia theo ảnh.** Các ảnh cùng slide là cùng bệnh nhân, cùng lần nhuộm, nên rất giống nhau. Nếu một ảnh ở train và ảnh kia ở tập giữ lại, mô hình chỉ cần nhớ màu của slide.

```python
groups = tr.image_filename.map(slide_of)          # 'LSIL_45_3.png' -> 'LSIL_45'
skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
```

Đã kiểm tra trên `nodes.csv`: **0** slide nằm ở hai fold; train và val có **0** slide chung, **0** ảnh trùng nội dung (so mã MD5).

**Bằng chứng thực nghiệm.** Ver1 lúc đầu chia fold theo ảnh, sau đó sửa thành theo slide. Cùng mô hình giai đoạn 1:

| Cách chia fold | OOF macro-F1 | Hold-out macro-F1 |
|---|---|---|
| Theo ảnh (có rò rỉ) | 0,391 | 0,330 |
| Theo slide (đã sửa) | 0,298 | 0,336 |

Điểm trên val gần như không đổi, còn điểm OOF rơi 0,093. Phần mất đi đó phần lớn là điểm ảo do rò rỉ slide.

**2. Val tách khỏi gradient.** Val mang `fold = −1`; cả hai giai đoạn đều lọc bỏ nó khi lấy tập train. Trọng số lớp và trọng số ảnh cũng chỉ tính từ train.

**3. Xác suất out-of-fold giữa hai giai đoạn.** Giai đoạn 2 dùng xác suất của giai đoạn 1 làm đầu vào. Nếu lấy từ mô hình đã học chính nhân đó, xác suất sẽ "biết trước" đáp án. Vì vậy ảnh thuộc fold f chỉ dùng mô hình chưa học fold f:

```python
models = [enc[fold]] if fold >= 0 and fold in enc else list(enc.values())
```

**4. Mỗi ảnh một đồ thị riêng**, nên không có cạnh nào nối ảnh train với ảnh val.

**5. Nhãn không phải đầu vào.** Đặc trưng nút chỉ gồm CLS và xác suất dự đoán. Nút thêm từ nhãn (`gt_added`) bị loại khi chấm mAP.

**6. Chọn GNN bằng OOF**, không bằng val.

## 6.2. Những chỗ chưa kín, cần nói thật

| Chỗ hở | Hệ quả |
|---|---|
| **Epoch của RT-DETR được chọn bằng mAP trên val** (dừng sớm, `best.pt`) | Điểm val hơi lạc quan. Đây là chỗ hở rõ nhất; đúng ra phải chọn bằng một fold trong train |
| Hold-out được in ra sau mỗi thử nghiệm | Người làm có nhìn thấy val khi ra quyết định, dù GNN chọn bằng OOF |
| Đồ thị val dùng để đo có chứa 139 nút `gt_added` (0,5% số nút) làm hàng xóm | Ảnh hưởng nhỏ. `s23_val_final.py` đã bỏ các nút này, kết quả đo lại chưa có |
| OOF của giai đoạn 2 không lồng hoàn toàn: xác suất của các fold train đến từ mô hình đã học fold f | OOF giai đoạn 2 có thể hơi lạc quan; val không bị ảnh hưởng |
| Detector học trên chính các ảnh train sinh ra nút | Không rò rỉ sang val, nhưng nút train "đẹp" hơn nút val |
| StainNet dùng bản tinh chỉnh trên RIVA + CRIC | Trái quy định chỉ dùng RIVA. Chưa rõ nó có dùng ảnh val hay không. Ver2 còn dùng, từ ver3 đến mô hình cuối đã bỏ |

**Về tập final:** cả 6 tên slide của final (và 4 trong 7 của test sơ bộ) trùng tên slide trong train, ví dụ `HSIL_12`. Nội dung ảnh không trùng, và chưa xác định được đó là cùng một slide hay chỉ trùng cách đánh số của ban tổ chức. Đây là cách chia của cuộc thi, không phải lỗi của ver1. Nhãn final không công bố nên không thể dùng để huấn luyện.

---

# 7. Kết luận

- GNN **không giúp ích**: GATv2 đạt macro-F1 0,337 trên val, ngang giai đoạn 1 chưa có đồ thị (0,338).
- Lý do: nhãn hàng xóm chỉ có ích khi là nhãn **thật** (đoán theo đa số hàng xóm đúng 70,0%). Khi suy luận chỉ có nhãn dự đoán, độ đúng còn 52,2%, thấp hơn phân loại từng nhân (57,7%).
- ASC-US và ASC-H có F1 bằng 0, do quá ít mẫu và dễ lẫn với lớp bên cạnh.
- Các ver sau giữ lại RT-DETR, ghép Hungarian và họ mô hình UNI; bỏ GNN.

**Nguồn số liệu:** `logs/det_train.log`, `logs/chain_slidefolds.log`, `logs/s07.log` (chia theo ảnh), `logs/s11_slidefolds.log`, `logs/s11_none_v2.log`, `results/bang_diem.txt`.
