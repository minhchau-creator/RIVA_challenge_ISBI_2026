"""T152 bước 3 · Giải mã query đã dump (+ Δlogit của module ngữ cảnh) thành CSV box ĐÚNG như suy luận mmdet của top1, KHÔNG cần GPU:
  tái tạo CoDeformDETRHead._get_bboxes_single (with_nms vì test_cfg có nms): sigmoid -> topk(num_query) trên (query, lớp) -> box cxcywh -> xyxy
  -> clamp theo img_shape -> / scale_factor -> mmcv batched_nms (soft-NMS của config) -> [:max_per_img]; rồi định dạng như infer_codetr.py
  (lọc conf >= 0.001, tối đa 300 / lớp, tâm box + edge_fix). Ghi <WORK>/<name>_raw.csv (cột image_filename,x,y,conf,class) cho val + test.
Chạy trong env codetr, TỪ thư mục Co-DETR (cần mmcv):
  python -u .../t152_decode.py --config <cfg> --dump <WORK>/t152 --name t152base                     (Δ = 0: phải tái tạo top1_raw.csv, val ~0.2440)
  python -u .../t152_decode.py --config <cfg> --dump <WORK>/t152 --name t152_valcv --delta delta_valcv.npz
"""
# THƯ VIỆN
import argparse
import os
import time

import numpy as np
import torch


# Đổi điểm lớp đã lưu (có thể đã chỉnh thêm) trở lại thành khung dự đoán.
def main(a):
    from mmcv import Config
    from mmcv.ops import batched_nms
    cfg = Config.fromfile(a.config); tc = cfg.model.test_cfg; tc = tc[0] if isinstance(tc, (list, tuple)) else tc
    nms_cfg = tc.get("nms", None); score_thr = tc.get("score_thr", 0); print(f"[decode] nms {nms_cfg} | max_per_img {a.max_per_img}", flush=True)
    dl = dict(np.load(os.path.join(a.dump, a.delta), allow_pickle=True)) if a.delta else {}
    out = open(os.path.join(a.work, f"{a.name}_raw.csv"), "w"); out.write("image_filename,x,y,conf,class\n"); t0 = time.time(); ncls = {}
    # Làm cho val và test.
    for split in ("val", "test"):
        z = np.load(os.path.join(a.dump, f"dump_{split}.npz"), allow_pickle=True)
        names, logit, coord, shp, sfs = list(z["names"]), z["logit"], z["coord"], z["img_shape"], z["scale_factor"]
        if dl:
            assert list(dl[f"names_{split}"]) == names, f"delta {split} khác thứ tự ảnh"
            logit = logit + dl[f"delta_{split}"]
        nq, C = logit.shape[1:]
        # Mỗi ảnh: lấy khung điểm cao, lọc trùng (NMS), ghi CSV.
        for i, n in enumerate(names):
            s = torch.from_numpy(logit[i]).sigmoid(); scores, idx = s.view(-1).topk(nq if nms_cfg else a.max_per_img)
            lab = idx % C; bb = torch.from_numpy(coord[i])[idx // C]; keep = scores > score_thr; scores, lab, bb = scores[keep], lab[keep], bb[keep]
            h, w = float(shp[i][0]), float(shp[i][1])
            xyxy = torch.stack([bb[:, 0] - bb[:, 2] / 2, bb[:, 1] - bb[:, 3] / 2, bb[:, 0] + bb[:, 2] / 2, bb[:, 1] + bb[:, 3] / 2], 1)
            xyxy[:, 0::2] = (xyxy[:, 0::2] * w).clamp(0, w); xyxy[:, 1::2] = (xyxy[:, 1::2] * h).clamp(0, h); xyxy = xyxy / torch.from_numpy(sfs[i])
            if nms_cfg:
                det, kp = batched_nms(xyxy.contiguous(), scores.contiguous(), lab, dict(nms_cfg)); det, lab = det[:a.max_per_img], lab[kp][:a.max_per_img]
            else:
                det = torch.cat([xyxy, scores[:, None]], 1)
            det, lab = det.numpy(), lab.numpy()
            for c in range(C):
                arr = det[lab == c]; arr = arr[arr[:, 4] >= a.min_conf][: a.per_class]; ncls[c] = ncls.get(c, 0) + len(arr)
                for x1, y1, x2, y2, sc in arr:
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    if a.edge_fix:
                        cx = x2 - 50 if x1 < 5 else (x1 + 50 if x2 > a.img - 5 else cx); cy = y2 - 50 if y1 < 5 else (y1 + 50 if y2 > a.img - 5 else cy)
                    out.write(f"{n},{cx:.3f},{cy:.3f},{sc:.6f},{c}\n")
        print(f"[decode] {a.name} {split}: {len(names)} ảnh   ({(time.time() - t0) / 60:.1f} phút)", flush=True)
    out.close(); print(f"-> {a.work}/{a.name}_raw.csv | số box theo lớp {dict(sorted(ncls.items()))}", flush=True)


# Đọc tham số dòng lệnh.
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--dump", required=True); ap.add_argument("--work", default=None)
    ap.add_argument("--name", required=True); ap.add_argument("--delta", default="")
    ap.add_argument("--max_per_img", type=int, default=300, help="như infer_codetr --max_per_img 300 của top1_raw.csv")
    ap.add_argument("--min_conf", type=float, default=0.001); ap.add_argument("--per_class", type=int, default=300)
    ap.add_argument("--edge_fix", action="store_true"); ap.add_argument("--img", type=int, default=1024)
    a = ap.parse_args(); a.work = a.work or os.path.dirname(a.dump.rstrip("/")); main(a)
