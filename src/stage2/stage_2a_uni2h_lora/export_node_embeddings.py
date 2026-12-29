"""(TUỲ CHỌN, KHÔNG thuộc bản cuối) XUẤT z = CLS 1536 của UNI2-h + LoRA v5 cho mọi nút -> z_train.npy, z_eval_f{f}.npy.
Chỉ thí nghiệm experiments/t172_branch_cls.py cần (học head trên z cố định). Mô hình cuối tự mã hoá lại trong lúc học đầu-cuối.
  z_train.npy      : nút train, mỗi nút qua model fold CHƯA thấy ảnh đó (out-of-fold)
  z_eval_f{f}.npy  : nút val / test qua model fold f
Chạy:  python -u src/stage2/stage_2a_uni2h_lora/export_node_embeddings.py --save ms_bgT1 [--reuse_train ms_bgC]
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.format import open_memmap
from tqdm import tqdm

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import N_FOLDS, WORK   # noqa: E402
from stage2.data_preparation.crop_around_nucleus import crop_nuclei, read_image_cached   # noqa: E402
from stage2.stage_2a_uni2h_lora.prediction_files import node_dir   # noqa: E402
from stage2.stage_2a_uni2h_lora.frozen_uni2h_lora import autocast   # noqa: E402
from stage2.stage_2a_uni2h_lora.predict_uni2h_lora import load_v5_folds, set_fold   # noqa: E402


@torch.no_grad()
def main(a, dev):
    D = node_dir(a.save); K = pd.read_csv(D / "keepers.csv")
    tr = np.flatnonzero(K.split.to_numpy() == "train"); ev = np.flatnonzero(K.split.to_numpy() != "train")
    folds = list(a.folds or range(N_FOLDS))
    backbone, model, view, cks = load_v5_folds(a.save, folds, dev)
    with autocast(dev):
        dim = model.encode(torch.zeros(1, 3, view[1], view[1]).to(dev)).shape[1]
    z_train_path = D / "z_train.npy"; skip_train = False
    if a.reuse_train:                                                                 # nút train giống hệt bản khác -> chép z_train
        Sd = WORK / "t76" / a.reuse_train; Ks = pd.read_csv(Sd / "keepers.csv"); Ks = Ks[Ks.split == "train"]
        if len(Ks) == len(tr) and (Ks.node_id.to_numpy() == K.node_id.to_numpy()[tr]).all() and (Sd / "z_train.npy").exists():
            if not z_train_path.exists():
                shutil.copy(Sd / "z_train.npy", z_train_path)
            skip_train = True; print(f"z_train: chép từ {a.reuse_train}, chỉ mã hoá nút val / test", flush=True)
        else:
            print(f"!! --reuse_train {a.reuse_train}: nút train KHÔNG khớp -> mã hoá lại", flush=True)
    Z_train = open_memmap(z_train_path, mode="r+" if z_train_path.exists() else "w+", dtype=np.float16, shape=(len(tr), dim))
    XY, node_fold = K[["x", "y"]].to_numpy(), K.fold.to_numpy()
    pos_train = pd.Series(np.arange(len(tr)), index=tr)

    def run(rows_all, target, position, desc):
        for name, sub in tqdm(K.iloc[rows_all].groupby("image_filename", sort=False).indices.items(), desc=desc):
            rows = rows_all[sub]; image = read_image_cached(name)
            for i in range(0, len(rows), a.eval_bs):
                with autocast(dev):
                    z = model.encode(crop_nuclei(image, XY[rows[i:i + a.eval_bs]], *view).to(dev))
                target[position(rows[i:i + a.eval_bs])] = z.float().cpu().numpy().astype(np.float16)

    for fold_id, ck in zip(folds, cks):
        mark = D / f"done_f{fold_id}"
        if mark.exists():
            print(f"fold {fold_id}: đã xuất, bỏ qua", flush=True); continue
        set_fold(backbone, model, ck)
        Z_eval = open_memmap(D / f"z_eval_f{fold_id}.npy", mode="w+", dtype=np.float16, shape=(len(ev), dim))
        own = tr[node_fold[tr] == fold_id]
        print(f"=== fold {fold_id}: {len(own)} nút train (OOF), {len(ev)} nút val / test", flush=True)
        if not skip_train:
            run(own, Z_train, lambda x: pos_train[x].to_numpy(), f"fold {fold_id} train")
        pos_eval = pd.Series(np.arange(len(ev)), index=ev)
        run(ev, Z_eval, lambda x: pos_eval[x].to_numpy(), f"fold {fold_id} val/test")
        Z_eval.flush(); Z_train.flush(); mark.touch()
    print(f"-> {D}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default="ms_bgT1"); ap.add_argument("--folds", type=int, nargs="*", default=[])
    ap.add_argument("--reuse_train", default="", help="tên save t76 có CÙNG nút train -> chép z_train.npy")
    ap.add_argument("--eval_bs", type=int, default=128); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    main(a, torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu"))
