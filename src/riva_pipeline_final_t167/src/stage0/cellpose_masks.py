"""Stage 0 · Mask nhân CellposeSAM cho mọi ảnh (train / val / test / final) -> <RIVA_MASK_DIR>/<split>/<tên ảnh>.npz (khoá 'mask', instance id, 0 = nền).
Dùng Cellpose-SAM công khai (`pip install cellpose>=4`, model mặc định 'cpsam'). Bản trong đồ án dùng CellposeSAM đã fine-tune;
thí nghiệm thay bằng SAM công khai chỉ đổi mAP val .002–.004 -> pipeline không phụ thuộc mạnh vào bản mask.
Chạy (GPU):  python -u src/stage0/cellpose_masks.py [--splits train val test final] [--diameter 0]
"""
import argparse
import sys
import time
from pathlib import Path

# THƯ VIỆN
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MASK_DIR, images_of, load_image   # noqa: E402

# Tên thư mục con chứa mask của từng tập.
SUB = {"train": "train", "val": "val", "test": "test_prelim", "final": "test_final"}


# Tạo mask nhân cho các ảnh chưa có.
def main(a):
    # Bước 1: lập danh sách ảnh còn thiếu mask.
    todo, seen = [], set()
    for s in a.splits:
        for n in images_of(s):
            st = Path(n).stem
            if st in seen or any((MASK_DIR / d / (st + ".npz")).exists() for d in SUB.values()):   # đã có mask ở BẤT KỲ thư mục con nào -> bỏ qua
                continue                                                   # (bộ dữ liệu Kaggle vòng final: 'test' và 'final' là cùng 69 ảnh)
            seen.add(st); todo.append((s, n, MASK_DIR / SUB[s] / (st + ".npz")))
    print(f"[s00] {len(todo)} ảnh chưa có mask", flush=True)
    if not todo:
        return
    # Bước 2: chạy CellposeSAM từng ảnh và lưu file .npz.
    from cellpose import models
    m = models.CellposeModel(gpu=True); t0 = time.time()
    for k, (s, n, out) in enumerate(todo):
        out.parent.mkdir(parents=True, exist_ok=True)
        masks = m.eval(load_image(n), diameter=a.diameter or None, batch_size=a.bs)[0]
        np.savez_compressed(out, mask=masks.astype(np.int32))
        if (k + 1) % 50 == 0 or k + 1 == len(todo):
            print(f"[s00] {k + 1}/{len(todo)} ảnh | {(time.time() - t0) / 60:.1f} phút", flush=True)
    print(f"-> {MASK_DIR}", flush=True)


# Đọc tham số dòng lệnh.
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--splits", nargs="+", default=["train", "val", "test", "final"])
    ap.add_argument("--diameter", type=float, default=0.0, help="0 = để Cellpose tự ước lượng"); ap.add_argument("--bs", type=int, default=8)
    main(ap.parse_args())
