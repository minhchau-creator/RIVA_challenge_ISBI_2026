"""BLOCK 23 — Chạy trọn ver1 trên 131 ảnh val và 69 ảnh final bằng mô hình đã huấn luyện (không học lại, không dò tham số).
   ảnh -> RT-DETR (tâm, det_score) -> StainNet -> crop 100/300 -> UNI -> giai đoạn 1 (TB 5 fold) -> đồ thị kNN k=8 -> GNN (TB 5 fold)
Theo thiết kế gốc: imgsz 1024, det conf 0.05, không TTA. Chạy được bằng CPU (không có GPU thì tự dùng CPU).
Chạy: xem lệnh trong src/README.md mục "Đo val và nộp final".
Kết quả: ~/ver1_val_final/logits_<gnn>_<split>.csv và ~/ver1_val_final.tar.gz; ảnh xong được lưu cache, chạy lại thì chạy tiếp.
"""
import argparse, os, sys, tarfile, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; H = Path.home()


def tim(ten, *ds):
    for d in ds:
        if d and Path(d).expanduser().exists(): print(f"  {ten}: {d}", flush=True); return Path(d).expanduser()
    sys.exit(f"KHÔNG THẤY {ten}. Đã tìm: {[str(d) for d in ds if d]}")


E, A = os.environ.get, H / "ai4cytology"; REPO = HERE.parents[1]
print("Kiểm tra đường dẫn:")
os.environ["RIVA_WORK"] = str(tim("mô hình ver1", E("RIVA_WORK"), A / "data/riva_pipeline_ver1", REPO / "checkpoints"))
os.environ["RIVA_ANN_DIR"] = str(tim("nhãn", E("RIVA_ANN_DIR"), REPO / "data/riva_preliminar/annotations", A / "data/RIVA/annotations", A / "data/riva_preliminar/annotations", A / "data/RIVA/annotations/annotations"))
os.environ["RIVA_IMG_DIR"] = str(tim("ảnh", E("RIVA_IMG_DIR"), REPO / "data/riva_preliminar/images", A / "data/RIVA/images", A / "data/riva_preliminar/images", A / "data/RIVA/images/images"))
FINAL = tim("ảnh final", E("RIVA_FINAL_IMG_DIR"), A / "data/riva_final_evaluation/test", REPO / "data/riva_final_evaluation/test")
UNI = tim("UNI", Path(E("RIVA_UNI_DIR", "/khong")) / "pytorch_model.bin", A / "models/checkpoints/uni/pytorch_model.bin", A / "checkpoints/uni/pytorch_model.bin", REPO / "checkpoints/uni/pytorch_model.bin")
STAIN = tim("StainNet", E("RIVA_STAINNET"), A / "models/checkpoints/stainnet/StainNet-riva_cric_finetuned.pth", A / "checkpoints/stainnet/StainNet-riva_cric_finetuned.pth", REPO / "checkpoints/stainnet/StainNet-riva_cric_finetuned.pth")

import numpy as np, pandas as pd, torch, timm
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from config import NUM_CLASSES, N_FOLDS, WORK, IMG_DIR, ANN_DIR, GRID
from s01_preprocess import StainNet
from s04_crops import make_crops, to_vit_input, token_valid
from s07_stage1_encoder import CellEncoder
from s09_graph import build_knn
from s10_gnn_models import GNNNet

DEV = "cuda" if torch.cuda.is_available() else "cpu"
GNNS = ["none", "gcn", "sage", "gatv2", "edgeconv"]; L = [f"l{c}" for c in range(NUM_CLASSES)]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
LOG = {"stage1": .336, "none": .309, "gcn": .326, "sage": .317, "gatv2": .337, "edgeconv": .333}     # macro-F1 hold-out trong log cũ


def load_uni(depth=24):
    m = timm.create_model("vit_large_patch16_224", img_size=224, patch_size=16, init_values=1e-5, num_classes=0, dynamic_img_size=True, depth=depth)
    if depth == 24: m.load_state_dict(torch.load(UNI, map_location="cpu", weights_only=True), strict=True)
    m = m.half() if DEV == "cuda" else m
    return m.to(DEV).eval().requires_grad_(False)


def embed(m, crops, bs):
    """Như s05.embed; trên CPU dùng float32 thay cho fp16."""
    C, T = [], []
    for i in range(0, len(crops), bs):
        x = (torch.from_numpy(np.ascontiguousarray(crops[i:i + bs])).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD
        t = m.forward_features((x.half() if DEV == "cuda" else x).to(DEV)).float()
        T.append(F.adaptive_avg_pool2d(t[:, 1:].reshape(len(x), 14, 14, -1).permute(0, 3, 1, 2), GRID).flatten(2).transpose(1, 2)); C.append(t[:, 0])
    return torch.cat(C), torch.cat(T)


@torch.no_grad()
def main(a):
    out = Path(a.out).expanduser(); (out / "cache").mkdir(parents=True, exist_ok=True)
    if DEV == "cpu": torch.set_num_threads(a.threads)
    from ultralytics import RTDETR
    det = RTDETR(str(tim("RT-DETR ver1", a.detector, WORK / "detector_runs/rtdetr/weights/best.pt")))
    ld = lambda n, p: (n.load_state_dict(torch.load(p, map_location="cpu")), n.to(DEV).eval())[1]
    sn = ld(StainNet(), STAIN); enc = [ld(CellEncoder(), WORK / f"stage1/fold{f}.pt") for f in range(N_FOLDS)]
    nets = {g: [ld(GNNNet(g), WORK / f"stage2/{g}_fold{f}.pt") for f in range(N_FOLDS)] for g in GNNS}
    uni = load_uni(a.depth); print("Thiết bị:", DEV, "| đã nạp đủ mô hình", flush=True)
    gt = pd.read_csv(ANN_DIR / "val.csv"); t0 = time.time()
    for sp, d0 in (("val", IMG_DIR / "val"), ("final", FINAL)):
        files = sorted(d0.glob("*.png")); assert a.limit or len(files) == {"val": 131, "final": 69}[sp], (sp, len(files))
        n_ = a.limit or (a.limit_val if sp == "val" else 0); files = files[:n_] if n_ else files; rows = {g: [] for g in ["stage1"] + GNNS}
        for i, p in enumerate(files, 1):
            c = out / "cache" / f"{sp}_{p.stem}.npz"
            if not c.exists():
                img = np.asarray(Image.open(p).convert("RGB")).copy()
                b = det.predict(str(p), imgsz=1024, conf=0.05, max_det=300, device=0 if DEV == "cuda" else "cpu", verbose=False)[0].boxes
                xy, sc = b.xywh.cpu().numpy()[:, :2].astype(np.float32), b.conf.cpu().numpy().astype(np.float32)
                if not len(xy): print("không có nút:", p.name); continue
                x = torch.from_numpy(img).float().permute(2, 0, 1)[None].to(DEV) / 255
                st = ((sn((x - .5) / .5) * .5 + .5).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                nar, wide, nv, wv = make_crops(st, xy)
                cn, tn = embed(uni, np.stack([to_vit_input(k) for k in nar]), a.bs); _, tw = embed(uni, np.stack([to_vit_input(k) for k in wide]), a.bs)
                NV, WV = (torch.from_numpy(np.stack([token_valid(k) for k in v])).to(DEV) for v in (nv, wv))
                pr = torch.stack([F.softmax(m(tn, tw, NV, WV)[1], -1) for m in enc]).mean(0)
                np.savez(c, xy=xy, sc=sc, emb=cn.cpu().numpy().astype(np.float16), prob=pr.cpu().numpy())
                s = time.time() - t0; print(f"{sp} {i}/{len(files)} {p.name}: {len(xy)} nút | {s / 60:.1f} phút", flush=True)
            z = np.load(c); xy = z["xy"]; g3 = [t.to(DEV) for t in build_knn(xy, 8)]
            x = torch.cat([torch.from_numpy(z["emb"].astype(np.float32)), torch.from_numpy(z["prob"])], 1).to(DEV)
            for g in rows:
                lg = np.log(z["prob"] + 1e-9) if g == "stage1" else torch.stack([n(x, *g3).float() for n in nets[g]]).mean(0).cpu().numpy()
                d = pd.DataFrame(lg, columns=L); d.insert(0, "det_score", z["sc"]); d.insert(0, "y", xy[:, 1]); d.insert(0, "x", xy[:, 0]); d.insert(0, "image_filename", p.name); rows[g].append(d)
        for g in rows:
            d = pd.concat(rows[g], ignore_index=True); d.to_csv(out / f"logits_{g}_{sp}.csv", index=False)
            if sp == "val" and not (a.limit or a.limit_val):                                            # đối chiếu với log cũ: ghép 1-1 Hungarian <= 15 px
                Y, Q = [], []
                for f_, k in d.groupby("image_filename"):
                    t = gt[gt.image_filename == f_]; D = cdist(t[["x", "y"]], k[["x", "y"]]); r_, c_ = linear_sum_assignment(np.where(D <= 15, D, 1e6)); ok = D[r_, c_] <= 15
                    Y += t["class"].to_numpy()[r_[ok]].tolist(); Q += k[L].to_numpy().argmax(1)[c_[ok]].tolist()
                print(f"ĐỐI CHIẾU {g:9s} macro-F1 {f1_score(Y, Q, average='macro', labels=range(8), zero_division=0):.3f} (log cũ {LOG[g]:.3f}) | acc {np.mean(np.array(Y) == Q):.3f} | {len(Y)} nút khớp", flush=True)
        print(sp, "xong:", len(d), "nút,", d.image_filename.nunique(), "ảnh", flush=True)
    r = out.with_suffix(".tar.gz")
    with tarfile.open(r, "w:gz") as t:
        for f in sorted(out.glob("logits_*.csv")): t.add(f, "s23_val_final/" + f.name)
    print("=== DONE", r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--detector", default=""); ap.add_argument("--out", default="~/ver1_val_final")
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--threads", type=int, default=16); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--limit_val", type=int, default=0, help="chỉ chạy N ảnh val đầu (để đối chiếu), final vẫn đủ")
    ap.add_argument("--depth", type=int, default=24, help="chỉ đổi khi thử mã: 1 = UNI giả 1 khối, trọng số ngẫu nhiên")
    main(ap.parse_args())
