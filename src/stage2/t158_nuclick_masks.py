"""T158 bước 0: mask NHÂN ĐÚNG bằng NuClick (point prompt) tại MỌI điểm GT train — "đưa nhãn point vào làm point prompt để lấy vùng nhân đúng" (ý thầy).
Mỗi điểm GT: cửa sổ 128 x 128 ở thu phóng s (0.5 -> 256 px ảnh gốc), click dương tại GT, click âm tại các điểm GT khác trong cửa sổ (> 10 px),
giữ thành phần liên thông chứa click (như t156 / nuclick_feats). Lưu <WORK>/t158_nuclick/<ảnh>.npz: gxy (n, 2) toạ độ hình học GT, org (n, 2) gốc cửa sổ,
m (n, 128, 128) bool, s. t62 --pair_con --pair_mask nuclick dùng các mask này để quyết định cặp dương (trong nhân đúng) / âm.
Chạy: python -u src/stage2/t158_nuclick_masks.py --bundle ~/riva/monai_bundles"""
# THƯ VIỆN
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1]
for p in (SRC, SRC / "stage1", SRC / "stage3"):
    sys.path.insert(0, str(p))
from config import WORK, load_annotations, load_image, to_geom   # noqa: E402
from nuclick_feats import load_nuclick, window, dot, keep_cc, PS   # noqa: E402

OUT_DIR = WORK / "t158_nuclick"


# Tạo mask NuClick tại mọi điểm nhãn và lưu lại.
def main(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); net = load_nuclick(a.bundle, dev); OUT_DIR.mkdir(parents=True, exist_ok=True)
    ann = load_annotations(); ann = ann[ann.split == "train"].reset_index(drop=True); xy_all = to_geom(ann[["x", "y"]].to_numpy())
    groups = list(ann.groupby("image_filename").indices.items()); t0 = time.time(); areas, empty = [], 0
    for k, (name, idx) in enumerate(groups):
        dst = OUT_DIR / f"{name}.npz"
        if dst.exists():
            continue
        img = np.asarray(load_image(name)); img_t = torch.from_numpy(np.array(img, copy=True)).permute(2, 0, 1)[None].float(); g = xy_all[idx]
        X, org = [], []
        for c in g:
            p, (x0, y0) = window(img_t, c, a.scale); oth = g[np.hypot(*(g - c).T) > 10]
            X.append(torch.cat([p, dot([c], x0, y0, a.scale), dot(oth, x0, y0, a.scale)], 0)); org.append((x0, y0))
        with torch.no_grad():
            P = torch.cat([torch.sigmoid(net(torch.stack(X[i:i + 256]).to(dev)))[:, 0].cpu() for i in range(0, len(X), 256)]).numpy()
        u0 = PS // 2; M = np.stack([keep_cc(P[j] > 0.5, u0, u0) & (P[j] > 0.5) for j in range(len(g))])
        for j in range(len(g)):                                            # click không rơi vào vùng nào -> keep_cc lấy vùng lớn nhất: bỏ nếu không chứa / sát click
            if M[j].any() and not M[j][max(u0 - 3, 0):u0 + 4, max(u0 - 3, 0):u0 + 4].any():
                M[j] = False
        empty += int((~M.any((1, 2))).sum()); areas += list(M.sum((1, 2)) / a.scale ** 2)
        np.savez_compressed(dst, gxy=g.astype(np.float32), org=np.asarray(org, np.float32), m=M, s=np.float32(a.scale))
        if k % 100 == 0:
            print(f"   NuClick {k + 1}/{len(groups)} ảnh ({(time.time() - t0) / 60:.1f} phút)", flush=True)
    if areas:
        ar = np.asarray(areas); print(f"-> {OUT_DIR}: {len(ar)} điểm GT | mask rỗng {empty} ({empty / len(ar):.1%}) | diện tích nhân px² trung vị {np.median(ar[ar > 0]):.0f} (p10 {np.quantile(ar[ar > 0], .1):.0f}, p90 {np.quantile(ar[ar > 0], .9):.0f})", flush=True)
    else:
        print(f"-> {OUT_DIR}: đã có đủ", flush=True)


# Đọc tham số dòng lệnh.
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--bundle", required=True); ap.add_argument("--scale", type=float, default=0.5)
    main(ap.parse_args())
