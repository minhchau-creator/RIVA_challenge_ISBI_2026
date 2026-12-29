# File mô hình ver10

`t167_cervix_e2e_w01.pt` (3,2 MB) chứa các phần đã học: LoRA, head v5, khối hiệu chỉnh, PCA, thống kê chuẩn hoá và w = 0,1.
File không nằm trong git. UNI2-h, Co-DETR, NuClick và CellposeSAM không nằm trong file này, phải tải riêng (xem `README.md` ở gốc repo).

SHA-256: `cb4d85e3a574931fe259cda108a297a27297adcc510387f09417e5a207b07b29`

Đặt file vào `$RIVA3_WORK`, rồi chạy từ gốc repo:

```bash
source scripts/_common.sh
python -u src/stage3/cervix_e2e_model.py predict --bundle $RIVA3_WORK/t167_cervix_e2e_w01.pt --split final --tag model_final
```
