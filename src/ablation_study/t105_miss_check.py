"""T105 · hai câu hỏi (CPU, ~3 phút, chỉ phân tích):
Phần A — mask theo LỚP: trong các nút CÓ NHÃN, lớp nào bị SAM (t102) bỏ mà CellposeSAM có, và ngược lại (giải thích ASCH −.038 của v7pAB).
Phần B — bác sĩ có BỎ SÓT tế bào lớp hiếm không? Ứng viên = nút KHÔNG nhãn, cách mọi GT > 40 px, p_tb >= trung vị p_tb của nút có nhãn cùng split,
         argmax p(c | tb) = c. Đếm theo chẩn đoán SLIDE (tiền tố tên ảnh): nếu ứng viên ASCH dồn vào slide ASCH / HSIL nhiều hơn tỉ lệ
         -> có thể là bỏ sót thật; nếu rải đều -> phần lớn là model đoán nhầm.
         Lưu gallery ứng viên điểm cao nhất mỗi lớp hiếm (kèm gallery GT thật cùng lớp để so) -> NHỜ NGƯỜI XEM (thầy / bác sĩ) đánh giá.
Chạy:  python -u src/ablation_study/t105_miss_check.py   -> <OUT>/t105_miss_check/{gallery_*.png, cand.csv}
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import WORK, OUT, ANN_DIR, CLASSES, load_image   # noqa: E402
from t76_gnn_context import aligned, BG                       # noqa: E402

RARE = ["ASCUS", "ASCH", "HSIL", "SCC", "ENDO"]


def gallery(rows, path, title, n=40, half=64):
    from PIL import Image, ImageDraw
    rows = rows.head(n); cols = 8; nr = max(1, (len(rows) + cols - 1) // cols); W = 2 * half
    can = Image.new("RGB", (cols * W, nr * (W + 14) + 20), "white"); d = ImageDraw.Draw(can); d.text((4, 4), title, fill="black")
    cache = {}
    for k, r in enumerate(rows.itertuples()):
        if r.image_filename not in cache:
            cache = {r.image_filename: load_image(r.image_filename)}
        im = cache[r.image_filename]; x, y = int(r.x), int(r.y); H, Wd = im.shape[:2]
        c = np.full((W, W, 3), 255, np.uint8); y0, x0 = max(y - half, 0), max(x - half, 0); y1, x1 = min(y + half, H), min(x + half, Wd)
        c[y0 - (y - half):y0 - (y - half) + (y1 - y0), x0 - (x - half):x0 - (x - half) + (x1 - x0)] = im[y0:y1, x0:x1]
        c[half - 1:half + 2, half - 1:half + 2] = (255, 220, 0)
        px, py = (k % cols) * W, 20 + (k // cols) * (W + 14); can.paste(Image.fromarray(c), (px, py))
        d.text((px + 2, py + W), f"{r.image_filename.rsplit('.', 1)[0][:14]} {r.score:.2f}", fill="black")
    can.save(path)


def main(a):
    D = WORK / "t76" / a.save; R = OUT / "t105_miss_check"; R.mkdir(parents=True, exist_ok=True)
    K = pd.read_csv(D / "keepers.csv"); K["r"] = np.arange(len(K))
    # ---------- Phần A
    oldm = np.load(D / "morph.npy")[:, 6] > 0; pz = D / "morph_prompt_raw.npz"
    if pz.exists():
        sam = np.load(pz)["has"].astype(bool); lab = (K.Y < BG).to_numpy()
        print("== Phần A: nút CÓ NHÃN theo lớp — có mask CellposeSAM / SAM, và chỉ-1-bên", flush=True)
        rows = []
        for c, nm in enumerate(CLASSES):
            m = (K.Y == c).to_numpy()
            rows.append(dict(lop=nm, n=m.sum(), cellpose=oldm[m].mean(), sam=sam[m].mean(), chi_cellpose=(oldm & ~sam)[m].sum(), chi_sam=(sam & ~oldm)[m].sum(), ca_hai_khong=(~sam & ~oldm)[m].sum()))
        rows.append(dict(lop="nền (không nhãn)", n=(~lab).sum(), cellpose=oldm[~lab].mean(), sam=sam[~lab].mean(), chi_cellpose=(oldm & ~sam)[~lab].sum(), chi_sam=(sam & ~oldm)[~lab].sum(), ca_hai_khong=(~sam & ~oldm)[~lab].sum()))
        t = pd.DataFrame(rows); print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)
        z = np.load(pz); has = z["has"]
        if has.any():
            print(f"   diện tích SAM (px²) trung vị theo lớp: " + ", ".join(f"{nm} {np.exp(np.median(z['raw'][(K.Y == c).to_numpy() & has, 0])):.0f}" for c, nm in enumerate(CLASSES) if ((K.Y == c).to_numpy() & has).any()), flush=True)
    else:
        print("(bỏ Phần A: chưa có morph_prompt_raw.npz)", flush=True)
    # ---------- Phần B
    print("\n== Phần B: ứng viên lớp hiếm KHÔNG được gán nhãn", flush=True)
    gt = pd.concat([pd.read_csv(ANN_DIR / f"{s}.csv").assign(split=s) for s in ("train", "val")], ignore_index=True)
    parts = []
    for sp, name in (("train", a.oof), ("val", a.base)):
        Ks = K[K.split == sp].reset_index(drop=True); d = aligned(name, Ks, [sp])
        L = d[[f"logit_{c}" for c in range(BG)]].to_numpy(np.float64); pc = np.exp(L - L.max(1, keepdims=True)); pc /= pc.sum(1, keepdims=True)
        Ks["plab"] = d.plab.to_numpy(float); Ks["cls"] = pc.argmax(1); Ks["pcls"] = pc.max(1)
        for c, nm in enumerate(CLASSES):
            Ks[f"p_{nm}"] = pc[:, c]
        dist = np.full(len(Ks), 1e9)
        for f, idx in Ks.groupby("image_filename").indices.items():
            g = gt[gt.image_filename == f]
            if len(g):
                dist[idx] = cKDTree(g[["x", "y"]].to_numpy()).query(Ks.loc[idx, ["x", "y"]].to_numpy())[0]
        Ks["dgt"] = dist; Ks["thr"] = np.median(Ks.plab[Ks.Y < BG]); parts.append(Ks)
    A = pd.concat(parts, ignore_index=True); A["dx"] = A.image_filename.str.split("_").str[0]
    cand = A[(A.Y >= BG) & (A.dgt > 40) & (A.plab >= A.thr)].copy()
    labd = A[A.Y < BG].copy(); labd["cls"] = labd.Y.astype(int)
    print(f"ứng viên (không nhãn, cách GT > 40 px, p_tb >= trung vị nút có nhãn): {len(cand)} | nút có nhãn: {len(labd)}", flush=True)
    dxs = sorted(A.dx.unique()); nimg = A.groupby("dx").image_filename.nunique()
    for nm in RARE:
        c = CLASSES.index(nm); cc = cand[cand.cls == c]; ll = labd[labd.cls == c]
        print(f"\n-- {nm}: ứng viên {len(cc)} (p({nm}) trung vị {cc[f'p_{nm}'].median() if len(cc) else float('nan'):.2f}) | GT {len(ll)} | ứng viên / GT = {len(cc) / max(len(ll), 1):.2f}", flush=True)
        tab = pd.DataFrame({"ảnh": nimg, "GT": ll.groupby("dx").size(), "ứng viên": cc.groupby("dx").size()}).reindex(dxs).fillna(0).astype(int)
        tab["GT/ảnh"] = tab["GT"] / tab["ảnh"]; tab["ứng viên/ảnh"] = tab["ứng viên"] / tab["ảnh"]
        print(tab.to_string(float_format=lambda v: f"{v:.2f}"), flush=True)
        cc = cc.assign(score=cc.plab * cc[f"p_{nm}"]).sort_values("score", ascending=False); ll = ll.assign(score=ll.plab * ll[f"p_{nm}"]).sample(frac=1, random_state=0)
        gallery(cc, R / f"gallery_{nm}_ungvien.png", f"{nm}: {min(len(cc), 40)} ung vien KHONG nhan diem cao nhat (cham vang = tam)")
        gallery(ll, R / f"gallery_{nm}_GT.png", f"{nm}: 40 te bao GT ngau nhien de so sanh")
    cand.sort_values("plab", ascending=False).to_csv(R / "cand.csv", index=False, float_format="%.4f")
    print(f"\n-> {R}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--save", default="ms_bg"); ap.add_argument("--oof", default="MS_bg_oofall"); ap.add_argument("--base", default="MS_bg")
    main(ap.parse_args())
