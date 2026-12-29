"""Chạy Center-DETR (Co-DINO Swin-L, Track A, đội Kong) trên danh sách ảnh -> CSV box THEO LỚP (toạ độ NHÃN, tâm box) để chuyển thành điểm tế bào.
Chạy trong env codetr, TỪ thư mục ~/ai4cytology/Co-DETR (để import được projects.*):
  python -u ../riva_challenge/src/stage1/co-detr/infer_codetr.py --list ../riva_challenge/logs/codetr_imgs.txt --out ../riva_challenge/logs/codetr_raw_val.csv --splits val
"""
import argparse
import sys
import time

import numpy as np

sys.path.insert(0, ".")


def main(a):
    from mmdet.apis import init_detector, inference_detector
    try:
        import projects  # noqa: F401  (Co-DETR: đăng ký CoDETR / co_dino_head khi repo không được pip install)
    except ImportError:
        pass
    cfg = a.config
    if a.max_per_img:                                                       # nâng số box / ảnh của nhánh query (Co-DINO test_cfg[0]) để tăng recall điểm tế bào
        from mmcv import Config
        cfg = Config.fromfile(a.config); tc = cfg.model.test_cfg; (tc[0] if isinstance(tc, (list, tuple)) else tc)["max_per_img"] = a.max_per_img
    try:
        model = init_detector(cfg, a.ckpt, device=a.device)
    except TypeError:                                                       # bản fork cần thêm DatasetEnum
        from mmdet.core import DatasetEnum
        model = init_detector(cfg, a.ckpt, DatasetEnum.COCO, device=a.device)
    items = [l.rstrip("\n").split("\t") for l in open(a.list) if l.strip()]
    items = [(n, p) for s, n, p in items if s in a.splits]
    t0 = time.time(); out = open(a.out, "w"); out.write("image_filename,x,y,conf,class\n"); ncls = {}
    for k, (n, p) in enumerate(items):
        res = inference_detector(model, p)
        res = res[0] if isinstance(res, tuple) else res
        for c, arr in enumerate(res):
            arr = np.asarray(arr)
            if not len(arr):
                continue
            arr = arr[arr[:, 4] >= a.min_conf][: a.per_class]; ncls[c] = ncls.get(c, 0) + len(arr)
            for x1, y1, x2, y2, s in arr:
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                if a.edge_fix:                                              # (đội hạng 1) box bị cắt ở mép ảnh -> dựng lại tâm box 100 px từ cạnh còn lại
                    cx = x2 - 50 if x1 < 5 else (x1 + 50 if x2 > a.img - 5 else cx)
                    cy = y2 - 50 if y1 < 5 else (y1 + 50 if y2 > a.img - 5 else cy)
                out.write(f"{n},{cx:.3f},{cy:.3f},{s:.6f},{c}\n")
        if (k + 1) % 20 == 0 or k + 1 == len(items):
            out.flush(); print(f"[codetr] {k + 1}/{len(items)} ảnh | {(time.time() - t0) / 60:.1f} phút", flush=True)
    out.close(); print(f"-> {a.out} | số box theo chỉ số lớp: {dict(sorted(ncls.items()))}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="../Center-DETR/co_dino_5scale_swin_large_16e_o365tococo_yankong_a.py")
    ap.add_argument("--ckpt", default="../Center-DETR/weights/epoch_22.pth"); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--list", required=True); ap.add_argument("--out", required=True); ap.add_argument("--splits", nargs="+", default=["val"])
    ap.add_argument("--min_conf", type=float, default=0.001); ap.add_argument("--per_class", type=int, default=300)
    ap.add_argument("--max_per_img", type=int, default=0, help="ghi đè test_cfg max_per_img của nhánh query (0 = giữ config)")
    ap.add_argument("--edge_fix", action="store_true", help="dựng lại tâm cho box chạm mép ảnh (cách của đội hạng 1, model học box COCO bị cắt mép)")
    ap.add_argument("--img", type=int, default=1024)
    main(ap.parse_args())
