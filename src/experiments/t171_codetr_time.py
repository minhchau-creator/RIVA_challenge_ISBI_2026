"""T171 (phần Co-DETR) — chạy Co-DETR top-1 từng ảnh và đo thời gian. Chạy trong env codetr, TỪ thư mục Co-DETR/ (run_t171.sh lo việc này).
Ra: --out_csv (box, cùng định dạng top1_raw.csv) và --out_json (giây / ảnh, gồm cả đọc + tiền xử lý ảnh; KHÔNG tính nạp model)."""
# THƯ VIỆN
import argparse
import json
import sys
import time

import numpy as np

sys.path.insert(0, ".")


# Chạy Co-DETR từng ảnh và đo thời gian.
def main(a):
    import torch
    from mmcv import Config
    from mmdet.apis import init_detector, inference_detector
    try:
        import projects  # noqa: F401
    except ImportError:
        pass
    cfg = Config.fromfile(a.config); tc = cfg.model.test_cfg; (tc[0] if isinstance(tc, (list, tuple)) else tc)["max_per_img"] = 300
    t0 = time.time()
    try:
        model = init_detector(cfg, a.ckpt, device="cuda:0")
    except TypeError:                                                       # bản fork cần thêm DatasetEnum
        from mmdet.core import DatasetEnum
        model = init_detector(cfg, a.ckpt, DatasetEnum.COCO, device="cuda:0")
    load = time.time() - t0
    items = [l.rstrip("\n").split("\t") for l in open(a.list) if l.strip()]
    for _ in range(3):                                                      # khởi động CUDA, không tính giờ
        inference_detector(model, items[0][1])
    torch.cuda.reset_peak_memory_stats(); sec = {}; rows = 0
    with open(a.out_csv, "w") as f:
        f.write("image_filename,x,y,conf,class\n")
        for k, (n, p) in enumerate(items):
            torch.cuda.synchronize(); t = time.perf_counter()
            res = inference_detector(model, p)
            torch.cuda.synchronize(); sec[n] = time.perf_counter() - t
            res = res[0] if isinstance(res, tuple) else res
            for c, arr in enumerate(res):                                   # ghi box: như infer_codetr.py --edge_fix
                arr = np.asarray(arr)
                if not len(arr):
                    continue
                for x1, y1, x2, y2, s in arr[arr[:, 4] >= 0.001][:300]:
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    cx = x2 - 50 if x1 < 5 else (x1 + 50 if x2 > 1019 else cx); cy = y2 - 50 if y1 < 5 else (y1 + 50 if y2 > 1019 else cy)
                    f.write("%s,%.3f,%.3f,%.6f,%d\n" % (n, cx, cy, s, c)); rows += 1
            print("[codetr] %d/%d %s: %.3f s" % (k + 1, len(items), n, sec[n]), flush=True)
    json.dump(dict(sec=sec, load=load, peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20, gpu=torch.cuda.get_device_name(0), torch=torch.__version__),
              open(a.out_json, "w"))
    print("-> %s (%d box), %s" % (a.out_csv, rows, a.out_json), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("config", "ckpt", "list", "out_csv", "out_json"):
        ap.add_argument("--" + k, required=True)
    main(ap.parse_args())
