# RIVA Cervical Cytology Challenge (ISBI 2026) — Track A

Phát hiện + phân loại tế bào cổ tử cung theo 8 lớp Bethesda trên ảnh phết Pap. Kiến trúc tốt nhất: **Kaggle final mAP50-95 = 0.18623**.

- Stage 1 · phát hiện tế bào (RT-DETR cho ảnh train + Center-DETR cho val / test / final)
- Stage 2 · phân loại từng tế bào (UNI2-h + LoRA → head cây HGB)
- Stage 3 · hậu xử lý → file nộp

👉 Hướng dẫn cài đặt và chạy: [`src/riva_pipeline_3/best/README.md`](src/riva_pipeline_3/best/README.md)
