# RIVA Cervical Cytology Challenge (ISBI 2026) — Track A

Phát hiện và phân loại nhân tế bào cổ tử cung theo 8 lớp Bethesda trên ảnh phết Pap (mAP50-95, box cố định 100 × 100 px).

**Mô hình cuối T167 (đầu-cuối): Kaggle final mAP50-95 = 0.22294** (val 0.2504). Co-DETR của đội top 1 chạy một mình: 0.20934.

- Tầng 1 · Co-DETR của đội top 1 Track A (jht010312, repo peter-fei/ISBI-RIVA; ghi công), đóng băng: tâm nhân + điểm lớp `s_c`.
- Tầng 2 · học đầu-cuối trong MỘT vòng lặp / MỘT optimizer: crop quanh nút → UNI2-h + LoRA → head v5 (9 lớp, có lớp nền) → khối hiệu chỉnh (cổng Confidence; nhánh M hình thái so trong ảnh; nhánh R ngữ cảnh ảnh; Δ bị chặn).
- Hợp nhất · `logit s′_c = logit s_c + w · (log q_c − TB)`, w = 0.1 → top-8 lớp, bỏ trùng 8 px → file nộp.

👉 Hướng dẫn cài đặt, cấu trúc thư mục và cách chạy: [`src/README.md`](src/README.md)

`riva_metrics/`: bộ chấm điểm chính thức của RIVA.
