"""Dựng dữ liệu + lệnh train lại UNI2-h LoRA theo 5 FOLD, CHỈ ảnh train RIVA (không val RIVA, không CRIC / APC).
- Crop 224 x 224 quanh TỪNG điểm GT (toạ độ nhãn) trên ảnh gốc, bằng đúng crop_square (pad soi gương) mà t55 / t56 dùng khi suy luận;
  nhãn = nhãn bác sĩ trong annotation (KHÔNG dùng bộ crop cũ của repo ai4cytology: bộ đó trộn crop theo tâm nhân CellposeSAM
  với nhãn bỏ phiếu và có bản 6 lớp đánh số khác). Augment (lật / xoay / jitter màu) do train_lora_fewshot.py làm khi train.
- Fold theo SLIDE, đúng như tầng 3 của v3 (t18.assign_folds): fold{f}_train = ảnh train không thuộc fold f, fold{f}_val = fold f,
  val_riva = val chính thức (chỉ để đo, không dùng chọn gì). Nhãn ghi theo thứ tự lớp của repo (NILM, INFL, ENDO, ASCUS, LSIL, ASCH, HSIL, SCC).
- Sinh <RIVA3_WORK>/lora_folds/run_train.sh: 5 lệnh train_lora_fewshot.py, tham số lấy từ result.json của bản LoRA cũ (--ref).

Chạy:  python src/t57_lora_folds.py --research ~/ai4cytology --ref ~/ai4cytology/outputs/lora_full/uni2h/lr3e-4/result.json
       bash $RIVA3_WORK/lora_folds/run_train.sh
Sau đó: t56_lora_nodes.py --lora_ckpt "$RIVA3_WORK/lora_folds/fold{f}/lora_head.pth"
Ablation StainNet: --stain --out lora_folds_stain (crop lấy trên ảnh đã StainNet, còn lại giữ nguyên).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from config import WORK, N_FOLDS, load_annotations, load_image
from t18_match_nodes import assign_folds
from t55_lora_cls import LORA_CLASSES, import_research
from features import stainnet_normalize

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--research", default="~/ai4cytology", help="gốc repo ai4cytology (để lấy crop_square và script train)")
    ap.add_argument("--ref", default="", help="result.json của bản LoRA cũ để lấy tham số train")
    ap.add_argument("--encoder", default="uni2h"); ap.add_argument("--side", type=int, default=224)
    ap.add_argument("--out", default="lora_folds"); ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--stain", action="store_true", help="chuẩn hoá màu StainNet cả ảnh trước khi crop (ablation)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--balance", type=int, default=3000, help="lặp dòng của mỗi lớp trong danh sách TRAIN tới ít nhất N (augment khi train làm các bản lặp khác nhau); 0 = tắt")
    a = ap.parse_args()
    root = Path(a.research).expanduser()
    _, crop_square = import_research(root)
    out = WORK / a.out; cdir = out / "crops"; cdir.mkdir(parents=True, exist_ok=True)
    ann = load_annotations()
    fold_of = assign_folds(ann)
    rows = []                                                              # (đường dẫn crop, nhãn LoRA, split, fold)
    for f, g in tqdm(ann.groupby("image_filename")):
        img = None
        for k, (x, y, c) in enumerate(zip(g.x, g.y, g.class_name)):
            p = cdir / f"{f[:-4]}__g{k}.jpg"
            if not p.exists():
                if img is None:
                    img = load_image(f)
                    if a.stain:
                        img = stainnet_normalize(img, a.device)
                Image.fromarray(np.ascontiguousarray(crop_square(img, y, x, a.side))).save(p, quality=a.quality)
            rows.append((str(p), LORA_CLASSES.index(c), g.split.iloc[0], fold_of[f]))

    rng = np.random.default_rng(0)

    def balance(sel):
        if not a.balance:
            return sel
        res = []
        for lab in sorted({r[1] for r in sel}):
            rs = [r for r in sel if r[1] == lab]
            extra = max(0, a.balance - len(rs))
            res += rs + [rs[i] for i in rng.integers(len(rs), size=extra)]
        return res

    def write(name, sel):
        (out / name).write_text("".join(f"{p} {l}\n" for p, l, *_ in sel))
        c = Counter(LORA_CLASSES[l] for _, l, *_ in sel)
        print(f"  {name:18s} {len(sel):6d} crop | {dict(sorted(c.items()))}")
    tr = [r for r in rows if r[2] == "train"]
    write("val_riva.txt", [r for r in rows if r[2] == "val"])
    write("all_train.txt", balance(tr))
    for f in range(N_FOLDS):
        write(f"fold{f}_train.txt", balance([r for r in tr if r[3] != f]))
        write(f"fold{f}_val.txt", [r for r in tr if r[3] == f])

    ref = json.loads(Path(a.ref).expanduser().read_text())["args"] if a.ref else {}
    keep = {k: ref[k] for k in ("lora_rank", "lora_alpha", "lora_targets", "lr", "weight_decay", "steps", "warmup_frac",
                                "batch_size", "eval_every", "seed") if ref.get(k) is not None}
    keep.setdefault("lr", 3e-4)
    opt = " ".join(f"--{k.replace('_', '-')} {v}" for k, v in keep.items())
    print("tham số train (từ --ref):", keep)
    cmds = [f"cd {root}", "set -e"]
    for f in range(N_FOLDS):
        cmds.append(f"python scripts/classification/train_lora_fewshot.py --encoder {a.encoder} --train {out}/fold{f}_train.txt "
                    f"--val {out}/fold{f}_val.txt --test riva_val={out}/val_riva.txt {opt} --out-dir {out}/fold{f} "
                    f"2>&1 | tee {out}/fold{f}.log")
    (out / "run_train.sh").write_text("\n".join(cmds) + "\n")
    print("->", out / "run_train.sh")
