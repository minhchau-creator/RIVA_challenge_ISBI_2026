"""TẦNG 4 (bổ sung) · xác suất UNI2-h LoRA cho MỌI nút của v3 (cùng tâm tế bào), ghi vào bản sao node_feats với khoá 'plora' (N, 8).
Crop 224 x 224 trên ảnh GỐC quanh tâm (toạ độ nhãn), như pipeline cũ (t55). Lớp đã ánh xạ theo tên sang thứ tự RIVA.
Dùng cho:  (c1) đặc trưng thêm của nút ở tầng 4 (t42 tự dùng nếu có 'plora');  (c2) trộn xác suất ở tầng 5 (t51 --lora_w).
LƯU Ý: checkpoint LoRA lora_full đã được train trên crop của ảnh train VÀ val RIVA -> trên các ảnh đó 'plora' là in-sample
(lạc quan quá mức), khác với xác suất OOF của tầng 3.

Chạy (5 fold, khuyến nghị):  python src/t56_lora_nodes.py --out node_feats_lora --research ~/ai4cytology \
           --lora_ckpt "$RIVA3_WORK/lora_folds/fold{f}/lora_head.pth"
      {f} trong đường dẫn -> ảnh train fold f dùng model fold f (OOF), ảnh val / test dùng trung bình 5 model.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from config import WORK, CLASSES, N_FOLDS, image_path, to_label
from t55_lora_cls import import_research, lora_probs, LORA_CLASSES

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.environ.get("RIVA3_NF", "node_feats"), help="thư mục node_feats nguồn trong RIVA3_WORK")
    ap.add_argument("--out", default="node_feats_lora"); ap.add_argument("--research", default="~/ai4cytology")
    ap.add_argument("--encoder", default="uni2h"); ap.add_argument("--lora_ckpt", required=True); ap.add_argument("--rank", type=int, default=2)
    ap.add_argument("--splits", nargs="*", default=[], help="chỉ các split này của node_feats (train / val / test)")
    ap.add_argument("--pred_name", default="", help="ghi luôn stage4/pred_<tên>.csv với logit = log p_LoRA (bỏ qua tầng 4) để t51 tạo file nộp")
    ap.add_argument("--side", type=int, default=224); ap.add_argument("--bs", type=int, default=128); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    load_fm, crop_square = import_research(a.research)
    to_riva = np.array([CLASSES.index(c) for c in LORA_CLASSES])
    src, out = WORK / a.src, WORK / a.out
    out.mkdir(parents=True, exist_ok=True)
    files = [p for p in sorted(src.glob("*.npz")) if not (out / p.name).exists()]
    per_fold = "{f}" in a.lora_ckpt                       # 5 checkpoint theo fold -> xác suất OOF cho ảnh train
    folds = list(range(N_FOLDS)) if per_fold else [None]
    if a.splits:                                                           # ví dụ --splits val test: bỏ ảnh train (không cần khi không train tầng 4)
        files = [p for p in files if str(np.load(p)["split"]) in a.splits]
    meta = {p: int(np.load(p)["fold"]) for p in files}
    acc = {p: None for p in files}                         # tổng xác suất cho ảnh val / test (trung bình các model)

    def probs_of(model, tf, p):
        z = np.load(p); img = np.asarray(Image.open(image_path(p.name[:-4])).convert("RGB"))
        crops = [crop_square(img, cy, cx, a.side) for cx, cy in to_label(z["xy"])]
        P = np.zeros((len(crops), len(CLASSES)), np.float32)
        if len(crops):
            P[:, to_riva] = lora_probs(model, tf, crops, dev, a.bs)
        return P

    def save(p, P):
        z = dict(np.load(p)); z["plora"] = P.astype(np.float16); np.savez(out / p.name, **z)

    for f in folds:
        ck = str(Path(a.lora_ckpt.replace("{f}", str(f)) if f is not None else a.lora_ckpt).expanduser())
        cwd = os.getcwd(); os.chdir(Path(a.research).expanduser())
        try:
            model, tf = load_fm(a.encoder, ck, dev, rank=a.rank)
        finally:
            os.chdir(cwd)
        todo = [p for p in files if f is None or meta[p] == f or meta[p] < 0]
        for p in tqdm(todo, desc=f"fold {f}" if f is not None else "LoRA"):
            P = probs_of(model, tf, p)
            if f is None or meta[p] == f:                  # ảnh train của fold f (hoặc 1 checkpoint): ghi luôn
                save(p, P)
            else:                                          # val / test: cộng dồn, ghi sau khi đủ 5 model
                acc[p] = P if acc[p] is None else acc[p] + P
        del model; torch.cuda.empty_cache()
    for p, P in acc.items():
        if P is not None and not (out / p.name).exists():
            save(p, P / len(folds))
    print(f"-> {out} ({len(files)} ảnh{', OOF theo 5 fold' if per_fold else ''})")
    if a.pred_name:                                                        # bộ phân loại = LoRA (không dùng tầng 3, 4)
        import pandas as pd
        parts = []
        for p in sorted(out.glob("*.npz")):
            z = np.load(p)
            d = pd.DataFrame(dict(node_id=z["node_id"], image_filename=p.name[:-4], split=str(z["split"]), x=z["xy"][:, 0], y=z["xy"][:, 1],
                                  det_score=z["det_score"], source_gt=z["source_gt"], y_label=z["y_label"], ord=0.0, plab=1.0))
            parts.append(d.join(pd.DataFrame(np.log(z["plora"].astype(np.float32) + 1e-8), columns=[f"logit_{c}" for c in range(len(CLASSES))])))
        (WORK / "stage4").mkdir(exist_ok=True)
        pd.concat(parts, ignore_index=True).to_csv(WORK / "stage4" / f"pred_{a.pred_name}.csv", index=False, float_format="%.5f")
        print("->", WORK / "stage4" / f"pred_{a.pred_name}.csv")
