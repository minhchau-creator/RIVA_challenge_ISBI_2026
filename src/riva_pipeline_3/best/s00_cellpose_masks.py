"""Stage 0 · Mask nhân CellposeSAM cho mọi ảnh (train / val / test / final) -> <RIVA_MASK_DIR>/<split>/<tên ảnh>.npz (khoá 'mask', instance id, 0 = nền).
Dùng Cellpose-SAM công khai (`pip install cellpose>=4`, model mặc định 'cpsam'). Bản trong đồ án dùng CellposeSAM đã fine-tune;
thí nghiệm thay bằng SAM công khai chỉ đổi mAP val .002–.004 -> pipeline không phụ thuộc mạnh vào bản mask.
Chạy (GPU):  python -u src/riva_pipeline_3/best/s00_cellpose_masks.py [--splits train val test final] [--diameter 0]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MASK_DIR, images_of, load_image   # noqa: E402

SUB = {"train": "train", "val": "val", "test": "test_prelim", "final": "test_final"}


def main(a):
    from cellpose import models
    m = models.CellposeModel(gpu=True); t0 = time.time()
    for s in a.splits:
        names = images_of(s); od = MASK_DIR / SUB[s]; od.mkdir(parents=True, exist_ok=True)
        for k, n in enumerate(names):
            out = od / (Path(n).stem + ".npz")
            if out.exists():
                continue
            masks = m.eval(load_image(n), diameter=a.diameter or None, batch_size=a.bs)[0]
            np.savez_compressed(out, mask=masks.astype(np.int32))
            if (k + 1) % 50 == 0 or k + 1 == len(names):
                print(f"[s00] {s}: {k + 1}/{len(names)} ảnh | {(time.time() - t0) / 60:.1f} phút", flush=True)
    print(f"-> {MASK_DIR}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--splits", nargs="+", default=["train", "val", "test", "final"])
    ap.add_argument("--diameter", type=float, default=0.0, help="0 = để Cellpose tự ước lượng"); ap.add_argument("--bs", type=int, default=8)
    main(ap.parse_args())
