"""T152 bước 1 · Dump đặc trưng QUERY của Co-DETR top1 (ĐÓNG BĂNG, chỉ suy luận) để học module ngữ cảnh ngoài mmdet.
Mỗi ảnh lưu cho TẤT CẢ query (1500) của lớp decoder CUỐI:
  emb   (nq, 256) fp16 : đầu vào cls_branches[L-1] (= hs lớp cuối)  — thứ head phân lớp nhìn thấy
  logit (nq, 8)   fp32 : logit lớp gốc của top1 (sigmoid = điểm gốc)
  cxy   (nq, 2)   fp32 : tâm box theo toạ độ ảnh gốc (đã edge_fix như infer_codetr.py) = toạ độ nhãn
  coord (nq, 4)   fp32 : box chuẩn hoá cxcywh thô + img_shape, scale_factor -> t152_decode.py giải mã ĐÚNG như mmdet (soft-NMS)
Ghi <out>/dump_<split>.npz (names, emb, logit, cxy). Chạy trong env codetr, TỪ thư mục Co-DETR:
  python -u .../t152_dump_queries.py --config ... --ckpt ... --list t152_imgs.txt --out <WORK>/t152 --splits train val test
"""
# THƯ VIỆN
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, ".")


# Chạy Co-DETR và lưu lại thông tin bên trong của từng query (đối tượng ứng viên).
def main(a):
    import torch
    from mmdet.apis import init_detector, inference_detector
    import projects  # noqa: F401
    # KHỐI 1. Nạp mô hình và gắn 'móc' để bắt lấy đặc trưng ở lớp cuối.
    model = init_detector(a.config, a.ckpt, device=a.device); qh = model.query_head
    L = qh.transformer.decoder.num_layers; cap = {}
    qh.cls_branches[L - 1].register_forward_pre_hook(lambda m, inp: cap.__setitem__("hs", inp[0].detach()))

    _gb = qh.get_bboxes                                                      # head gọi self.forward() trực tiếp (hook không chạy) -> bắt ở get_bboxes

    def get_bboxes(all_cls_scores, all_bbox_preds, *rest, **kw):
        cap["logit"], cap["coord"] = all_cls_scores[-1].detach(), all_bbox_preds[-1].detach()
        cap["meta"] = (kw.get("img_metas") or next(r for r in rest if isinstance(r, list) and r and isinstance(r[0], dict)))[0]   # (rest còn có list feature map)
        return _gb(all_cls_scores, all_bbox_preds, *rest, **kw)
    qh.get_bboxes = get_bboxes
    # KHỐI 2. Chạy từng ảnh, lưu đặc trưng, điểm lớp và toạ độ.
    items = [l.rstrip("\n").split("\t") for l in open(a.list) if l.strip()]
    os.makedirs(a.out, exist_ok=True)
    for split in a.splits:
        its = [(n, p) for s, n, p in items if s == split]; N = len(its)
        if not N:
            print(f"!! {split}: không có ảnh trong {a.list}", flush=True); continue
        emb = logit = cxy = None; t0 = time.time(); coord = np.zeros((N, 0, 4), np.float32); shp = np.zeros((N, 2), np.float32); sfs = np.zeros((N, 4), np.float32)
        for k, (n, p) in enumerate(its):
            with torch.no_grad():
                inference_detector(model, p)
            hs, lg, co, meta = cap["hs"][0], cap["logit"][0], cap["coord"][0], cap["meta"]
            if emb is None:
                nq = hs.shape[0]; emb = np.zeros((N, nq, hs.shape[1]), np.float16); logit = np.zeros((N, nq, lg.shape[1]), np.float32); cxy = np.zeros((N, nq, 2), np.float32)
                coord = np.zeros((N, nq, 4), np.float32)
            h, w = meta["img_shape"][:2]; sf = np.asarray(meta["scale_factor"], np.float32).reshape(-1)[:2]
            c = co.float().cpu().numpy(); x1 = np.clip((c[:, 0] - c[:, 2] / 2) * w, 0, w) / sf[0]; x2 = np.clip((c[:, 0] + c[:, 2] / 2) * w, 0, w) / sf[0]
            y1 = np.clip((c[:, 1] - c[:, 3] / 2) * h, 0, h) / sf[1]; y2 = np.clip((c[:, 1] + c[:, 3] / 2) * h, 0, h) / sf[1]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if a.edge_fix:                                                  # như infer_codetr.py --edge_fix
                cx = np.where(x1 < 5, x2 - 50, np.where(x2 > a.img - 5, x1 + 50, cx)); cy = np.where(y1 < 5, y2 - 50, np.where(y2 > a.img - 5, y1 + 50, cy))
            emb[k] = hs.half().cpu().numpy(); logit[k] = lg.float().cpu().numpy(); cxy[k] = np.stack([cx, cy], 1); coord[k] = c
            shp[k] = (h, w); sfs[k] = np.resize(np.asarray(meta["scale_factor"], np.float32).reshape(-1), 4)
            if (k + 1) % 50 == 0 or k + 1 == N:
                print(f"[t152 dump] {split} {k + 1}/{N} ảnh | {(time.time() - t0) / 60:.1f} phút", flush=True)
        np.savez(os.path.join(a.out, f"dump_{split}.npz"), names=np.array([n for n, _ in its]), emb=emb, logit=logit, cxy=cxy, coord=coord, img_shape=shp, scale_factor=sfs)
        print(f"-> {a.out}/dump_{split}.npz  emb {emb.shape}", flush=True)


# Đọc tham số dòng lệnh.
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--list", required=True); ap.add_argument("--out", required=True); ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--edge_fix", action="store_true"); ap.add_argument("--img", type=int, default=1024)
    main(ap.parse_args())
