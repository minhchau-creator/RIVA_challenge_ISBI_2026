"""v7 · MASK NHÂN THEO PROMPT: điểm RT-DETR (mỗi nút của t76/<save>/keepers.csv) -> point prompt -> SAM gốc (không fine-tune) -> 1 mask / nút.
Mục đích: (1) bỏ lệch detection <-> mask (CellposeSAM chỉ ghép được ~65 % nút); (2) bỏ câu hỏi 'chọn 2 bộ dữ liệu fine-tune CellposeSAM' (dùng trọng số SAM công khai, không học thêm gì).
Chọn mask: SAM trả 3 mask / điểm (nhỏ -> lớn). Giữ mask có diện tích trong [--amin, --amax], điểm IoU dự đoán >= --min_iou, rồi lấy mask có ĐỘ TƯƠNG PHẢN nhân cao nhất
(OD trung bình trong mask − OD vành 2–8 px ngoài mask; nhân Pap đậm hơn xung quanh). Không mask nào hợp lệ -> cờ = 0 (như cũ).
Đầu ra (<WORK>/t76/<save>/):
  morph_prompt.npy      (N, 7) giống morph.npy: z-score 6 cột [log diện tích, độ tròn, solidity, eccentricity, log chu vi, khoảng cách tâm/10] (thống kê từ nút TRAIN) + cờ
  morph_prompt_raw.npz  raw (N, 6), has (N,), iou, contrast, k (mask thứ mấy được chọn)
  <OUT>/t102_prompt_mask/*.png  ảnh chồng: xanh lá = mask SAM theo prompt, đỏ = mask CellposeSAM cũ, chấm vàng = nút
Chạy (GPU):  python -u src/ablation_study/t102_prompt_mask.py [--model facebook/sam-vit-huge] [--n_vis 8]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from skimage.measure import label, regionprops
from scipy.ndimage import binary_dilation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, load_image, load_mask   # noqa: E402

COLS = ["log_area", "circularity", "solidity", "eccentricity", "log_perimeter", "dist_centroid"]


def mask_feats(m, x, y, od):
    """m: mask bool (H, W) của 1 ứng viên. Lấy thành phần liên thông chứa điểm (hoặc lớn nhất). Trả (6 đặc trưng raw, tương phản) hoặc None."""
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = max(ys.min() - 10, 0), min(ys.max() + 11, m.shape[0]), max(xs.min() - 10, 0), min(xs.max() + 11, m.shape[1])
    c = m[y0:y1, x0:x1]; lab = label(c)
    py, px = int(np.clip(np.floor(y) - y0, 0, c.shape[0] - 1)), int(np.clip(np.floor(x) - x0, 0, c.shape[1] - 1))
    li = lab[py, px]
    if li == 0:
        li = int(np.argmax(np.bincount(lab.ravel())[1:])) + 1
    c = lab == li; r = regionprops(c.astype(np.uint8))[0]
    ring = binary_dilation(c, iterations=8) & ~binary_dilation(c, iterations=2); o = od[y0:y1, x0:x1]
    con = float(o[c].mean() - o[ring].mean()) if ring.any() else 0.0
    cy, cx = r.centroid[0] + y0 + 0.5, r.centroid[1] + x0 + 0.5
    circ = min(4 * np.pi * r.area / max(r.perimeter, 1e-6) ** 2, 1.0)
    return np.array([np.log(r.area), circ, r.solidity, r.eccentricity, np.log(max(r.perimeter, 1.0)), np.hypot(cx - x, cy - y) / 10.0], np.float32), con, c, (y0, x0)


def overlay(img, xy, chosen, old, path):
    from PIL import Image
    from skimage.segmentation import find_boundaries
    v = img.copy()
    if old is not None:
        v[find_boundaries(old, mode="inner")] = (230, 40, 40)
    for c, (y0, x0) in chosen:
        b = find_boundaries(c, mode="inner"); yy, xx = np.nonzero(b); v[yy + y0, xx + x0] = (30, 220, 60)
    for x, y in xy.astype(int):
        v[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3] = (255, 220, 0)
    Image.fromarray(v).save(path)


@torch.no_grad()
def main(a):
    from transformers import SamModel, SamProcessor
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); t0 = time.time()
    D = WORK / "t76" / a.save; K = pd.read_csv(D / "keepers.csv"); XY = K[["x", "y"]].to_numpy(np.float32)
    proc = SamProcessor.from_pretrained(a.model); model = SamModel.from_pretrained(a.model).to(dev).eval()
    part = D / "t102_partial.npz"
    if part.exists():
        z = np.load(part); raw, has, iou, con, kk, done = z["raw"], z["has"], z["iou"], z["con"], z["k"], set(z["done"].tolist())
    else:
        raw, has, iou, con, kk, done = np.zeros((len(K), 6), np.float32), np.zeros(len(K), bool), np.zeros(len(K), np.float32), np.zeros(len(K), np.float32), np.full(len(K), -1, np.int8), set()
    groups = list(K.groupby("image_filename", sort=False).indices.items())
    vis_dir = OUT / "t102_prompt_mask"; vis_dir.mkdir(parents=True, exist_ok=True)
    lab = K.Y.to_numpy() < 8 if "Y" in K else np.zeros(len(K), bool)
    vis = set(K[(K.split == "val") & lab].image_filename.value_counts().index[:a.n_vis])
    print(f"[t102] {len(groups)} ảnh, {len(K)} nút, model {a.model} trên {dev} | đã xong trước {len(done)} ảnh", flush=True)
    for n, (f, idx) in enumerate(groups):
        if f in done:
            continue
        img = load_image(f); od = -np.log((img.astype(np.float32).mean(2) + 1) / 256)
        inp = proc(images=img, return_tensors="pt"); emb = model.get_image_embeddings(inp["pixel_values"].to(dev))
        sc = inp["reshaped_input_sizes"][0].float() / inp["original_sizes"][0].float()          # (h, w) tỉ lệ ảnh gốc -> ảnh 1024
        chosen = []
        for s in range(0, len(idx), a.chunk):
            j = idx[s:s + a.chunk]; p = torch.from_numpy(XY[j]).float() * sc.flip(0)              # (x, y)
            out = model(image_embeddings=emb, input_points=p[None, :, None, :].to(dev), input_labels=torch.ones(1, len(j), 1, dtype=torch.long, device=dev), multimask_output=True)
            ms = proc.image_processor.post_process_masks(out.pred_masks.float().cpu(), inp["original_sizes"], inp["reshaped_input_sizes"])[0].numpy()   # (n, 3, H, W)
            sco = out.iou_scores[0].float().cpu().numpy()
            for t, i in enumerate(j):
                best = None
                for k in range(ms.shape[1]):
                    ar = int(ms[t, k].sum())
                    if ar < a.amin or ar > a.amax or sco[t, k] < a.min_iou:
                        continue
                    r = mask_feats(ms[t, k], XY[i, 0], XY[i, 1], od)
                    if r is not None and (best is None or r[1] > best[1][1]):
                        best = (k, r)
                if best is not None:
                    k, (v, c, cm, off) = best; raw[i], has[i], iou[i], con[i], kk[i] = v, True, sco[t, k], c, k
                    if f in vis:
                        chosen.append((cm, off))
        done.add(f)
        if f in vis:
            overlay(img, XY[idx], chosen, load_mask(f), vis_dir / (Path(f).stem + ".png"))
        if (n + 1) % 20 == 0 or n + 1 == len(groups):
            np.savez(part, raw=raw, has=has, iou=iou, con=con, k=kk, done=np.array(sorted(done)))
            el = time.time() - t0; print(f"[t102] ảnh {n + 1}/{len(groups)} | có mask {has[np.isin(K.image_filename, list(done))].mean():.1%} | {el / 60:.1f} phút", flush=True)
    # z-score theo nút TRAIN có mask (thống kê riêng của SAM, không dùng morph_stats.json của CellposeSAM)
    tr = (K.split == "train").to_numpy() & has; mu, sd = raw[tr].mean(0), raw[tr].std(0) + 1e-6
    z = (raw - mu) / sd; z[~has] = 0; M = np.concatenate([z, has[:, None].astype(np.float32)], 1).astype(np.float32)
    np.save(D / "morph_prompt.npy", M); np.savez(D / "morph_prompt_raw.npz", raw=raw, has=has, iou=iou, con=con, k=kk, mean=mu, std=sd)
    # so với CellposeSAM cũ
    old = np.load(D / "morph.npy"); oh = old[:, 6] > 0
    print(f"[t102] có mask: SAM prompt {has.mean():.1%} nút (nút có nhãn {has[lab].mean():.1%}) | CellposeSAM cũ {oh.mean():.1%} (có nhãn {oh[lab].mean():.1%})", flush=True)
    print(f"[t102] mask được chọn: nhỏ / vừa / lớn = " + " / ".join(f"{np.mean(kk[has] == k):.1%}" for k in range(3)) + f" | IoU dự đoán trung vị {np.median(iou[has]):.3f} | tương phản trung vị {np.median(con[has]):.3f}", flush=True)
    both = has & oh
    if both.sum() > 10:
        import json
        st = json.loads((WORK / "morph_stats.json").read_text()); la_old = old[both, 0] * st["std"][0] + st["mean"][0]
        print(f"[t102] {both.sum()} nút có cả 2 mask: tương quan log diện tích {np.corrcoef(la_old, raw[both, 0])[0, 1]:.3f}, diện tích trung vị cũ {np.exp(np.median(la_old)):.0f} vs SAM {np.exp(np.median(raw[both, 0])):.0f} px²", flush=True)
    print(f"-> {D / 'morph_prompt.npy'} | ảnh chồng: {vis_dir} | {(time.time() - t0) / 60:.1f} phút", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default="ms_bg"); ap.add_argument("--model", default="facebook/sam-vit-huge", help="tên HF hoặc thư mục local (SamModel)")
    ap.add_argument("--amin", type=int, default=40); ap.add_argument("--amax", type=int, default=8000, help="px²; mask lớn hơn = cả tế bào / cụm -> loại")
    ap.add_argument("--min_iou", type=float, default=0.5); ap.add_argument("--chunk", type=int, default=32); ap.add_argument("--n_vis", type=int, default=8)
    main(ap.parse_args())
