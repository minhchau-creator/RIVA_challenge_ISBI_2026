"""TẦNG 1 · bước 7 — Suy luận hiệu chỉnh tâm -> danh sách tế bào cuối của tầng 1 (toạ độ HÌNH HỌC).
1. Điểm xuất phát: nếu tâm detector nằm trong một mask nhân hợp lệ (diện tích trong khoảng bình thường) và cách tâm khối <= 10 px
   thì xuất phát từ tâm khối nhân, ngược lại giữ tâm detector.
2. Mỗi vòng (--rounds, mặc định 2): crop 128 tại tâm hiện tại, TTA 8 hướng lật/xoay (độ lệch dự đoán được biến đổi ngược rồi lấy trung bình).
3. An toàn: tổng độ dịch so với điểm xuất phát > 20 px, hoặc đỉnh heatmap không rõ (khối xác suất quanh đỉnh < --min_peak) -> giữ điểm xuất phát.
Giữ mọi điểm, kể cả điểm có độ tin cậy thấp. --no_model: chỉ áp dụng bước 1 (để làm ablation).

Chạy:  python src/stage1/rt-detr/t17_refine.py --cells fused.csv --out cells.csv
Kết quả: <RIVA3_WORK>/cells.csv : image_filename, x, y, det_score, x_det, y_det, start ('det' | 'nuc'), shift, peak, refined
"""
# THƯ VIỆN
import argparse
import json

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from config import WORK, S, NUC_START_PX, REFINE_MAX_SHIFT, load_image, load_mask
from geom import dihedral_tensor, dihedral_vec_inv
from t16_refiner import RefinerUNet, refiner_inputs, OUT_DIR


# Chọn điểm xuất phát: tâm khối nhân nếu đủ gần, không thì giữ tâm detector.
def start_points(g, m, nuc_img, area_rng):
    """g: DataFrame x, y của 1 ảnh. Trả (start (N, 2), nguồn (N,) 'det' | 'nuc')."""
    xy = g[["x", "y"]].to_numpy().astype(np.float64)
    st = xy.copy(); src = np.array(["det"] * len(xy), dtype=object)
    if m is None or nuc_img is None or len(xy) == 0:
        return st, src
    ids = m[np.clip(np.floor(xy[:, 1]).astype(int), 0, S - 1), np.clip(np.floor(xy[:, 0]).astype(int), 0, S - 1)]
    t = nuc_img.set_index("nuc_id")
    for k, i in enumerate(ids):
        if i > 0 and i in t.index and area_rng["area_min"] <= t.at[i, "area"] <= area_rng["area_max"]:
            c = np.array([t.at[i, "cx"], t.at[i, "cy"]])
            if np.hypot(*(c - xy[k])) <= NUC_START_PX:
                st[k] = c; src[k] = "nuc"
    return st, src


@torch.no_grad()
# Chạy mô hình ở 8 hướng lật/xoay rồi lấy trung bình cho ổn định.
def predict_offsets(net, img, binmask, centers, dev, tta, bs):
    """Độ lệch trung bình qua các biến thể lật/xoay + độ sắc đỉnh nhỏ nhất. centers: (N, 2)."""
    offs, peaks = np.zeros((len(centers), 2)), np.zeros(len(centers))
    for i in range(0, len(centers), bs):
        rgb, mask = refiner_inputs(img, binmask, centers[i:i + bs], dev)
        acc, pk = [], []
        for k in (range(8) if tta else [0]):
            dx, dy, peak = net.offset(net(dihedral_tensor(rgb, k), dihedral_tensor(mask, k)))
            acc.append(dihedral_vec_inv(torch.stack([dx, dy], 1).cpu().double().numpy(), k)); pk.append(peak.cpu().numpy())
        offs[i:i + bs] = np.mean(acc, 0); peaks[i:i + bs] = np.min(pk, 0)
    return offs, peaks


# CHƯƠNG TRÌNH CHÍNH
def main(a):
    # KHỐI 1. Đọc điểm phát hiện, bảng nhân và mô hình.
    cells = pd.read_csv(WORK / a.cells)
    if a.images:
        cells = cells[cells.image_filename.isin(set(a.images))]
    need = set(cells.image_filename)
    nuc = pd.concat(c[c.image_filename.isin(need)] for c in                # chỉ đọc nhân của các ảnh cần dùng (đỡ RAM)
                    pd.read_csv(WORK / "nuclei.csv", usecols=["image_filename", "nuc_id", "area", "cx", "cy"], chunksize=50000))
    by_nuc = dict(tuple(nuc.groupby("image_filename")))
    area_rng = json.loads((WORK / "nuclei_area_range.json").read_text())
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    net = None
    if not a.no_model:
        ck = torch.load(a.ckpt or OUT_DIR / "best.pt", map_location="cpu", weights_only=False)
        net = RefinerUNet(pretrained=False).to(dev).eval()
        net.load_state_dict(ck["state"])
    outs = []
    # KHỐI 2. Mỗi ảnh: hiệu chỉnh vài vòng.
    for f, g in tqdm(cells.groupby("image_filename")):
        g = g.reset_index(drop=True)
        m = load_mask(f)
        st, src = start_points(g, m, by_nuc.get(f), area_rng)
        cur = st.copy(); peak = np.ones(len(g))
        if net is not None and len(g):
            img = load_image(f); bm = (m > 0).astype(np.uint8) if m is not None else np.zeros((S, S), np.uint8)
            for _ in range(a.rounds):
                off, pk = predict_offsets(net, img, bm, cur, dev, not a.no_tta, a.bs)
                cur = cur + off; peak = np.minimum(peak, pk)
        # KHỐI 3. An toàn: dịch quá xa hoặc mô hình không chắc thì giữ tâm cũ.
        shift = np.hypot(*(cur - st).T)
        ok = (shift <= REFINE_MAX_SHIFT) & (peak >= a.min_peak)
        fin = np.where(ok[:, None], cur, st)
        outs.append(pd.DataFrame(dict(image_filename=f, x=fin[:, 0], y=fin[:, 1], det_score=g.det_score.to_numpy(),
                                      x_det=g.x.to_numpy(), y_det=g.y.to_numpy(), start=src, shift=shift, peak=peak,
                                      refined=ok & (net is not None))))
    out = pd.concat(outs, ignore_index=True)
    out.to_csv(WORK / a.out, index=False, float_format="%.6f")
    print(f"-> {WORK / a.out}: {len(out)} điểm | xuất phát từ nhân {np.mean(out.start == 'nuc'):.1%} | "
          f"được hiệu chỉnh {out.refined.mean():.1%} | dịch median {out['shift'].median():.2f} px")


# Đọc tham số dòng lệnh.
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="fused.csv"); ap.add_argument("--out", default="cells.csv")
    ap.add_argument("--ckpt", default=""); ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--no_tta", action="store_true"); ap.add_argument("--no_model", action="store_true")
    ap.add_argument("--min_peak", type=float, default=0.05, help="khối xác suất trong bán kính 3 px quanh đỉnh; thấp hơn -> giữ tâm cũ")
    ap.add_argument("--bs", type=int, default=256); ap.add_argument("--device", default="cuda")
    ap.add_argument("--images", nargs="*", default=[], help="chỉ chạy các ảnh này (thử nhỏ)")
    main(ap.parse_args())
