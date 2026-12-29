"""v5 · ý tưởng 1 — COPY-PASTE tế bào lớp hiếm cho DETECTOR (chỉ dữ liệu RIVA train): dựng <RIVA3_WORK>/<--out> (mặc định det_yolo_cp).
Chỉ dùng để train RT-DETR (thêm mục tiêu SCC / ENDO); KHÔNG dùng cho bộ phân loại (dán lên nền khác xoá ngữ cảnh thật của tế bào).
- Nguồn: tế bào GT của ảnh TRAIN thuộc --classes (mặc định SCC, ENDO); ô --patch px quanh tâm GT (toạ độ hình học, nhãn giữ phần lẻ dưới pixel).
- Mặt nạ dán (--mask):
    cell  (mặc định) hình TẾ BÀO: thành phần liên thông của vùng bắt màu (so với nền của chính ô) chứa NHÂN CellposeSAM của tế bào
          (không có nhân trong 10 px -> đĩa 6 px quanh tâm làm hạt giống), lấp lỗ, nở --dilate px để biên rơi vào nền, giới hạn trong ô tròn.
          --cell_mask_dir: thư mục mask TẾ BÀO (npz khoá 'mask', instance id như RIVA_mask) -> dùng thẳng mask tế bào chứa tâm.
    stain vùng bắt màu x ô tròn (bản trước) · disc  ô tròn viền mờ (bản đầu, để so sánh).
- Hoà ảnh: mặc định alpha mờ (gaussian --sigma) theo mặt nạ; --poisson: cv2.seamlessClone NORMAL (AUC thật / giả 0.894 vs 0.910
  của alpha, chênh trong sai số, nhưng làm PHAI MÀU tế bào -> nhãn "tế bào" cho bóng mờ; không dùng).
- MỒI NHỬ (--distractors, mặc định 1 x số tế bào dán): dán ô KHÔNG có GT (cách mọi GT > 48 px) bằng đúng quy trình đó nhưng KHÔNG gán nhãn
  -> dấu ghép xuất hiện cả ở chỗ có lẫn không có nhãn, detector không dùng được dấu ghép làm mẹo.
  Trước khi dán: màu ô nguồn x (nền đích / nền nguồn) từng kênh; chỉ dán chỗ nền đích sáng >= --min_bright; tâm dán cách mọi tâm >= --min_dist.
- Nguồn CÙNG TÔNG NHUỘM: chỉ lấy tế bào từ --tone_k ảnh gần ảnh đích nhất theo vector mật độ quang trung bình của vùng bắt màu (0 = tắt).
- train = ảnh train gốc (symlink) + --n_synth ảnh tổng hợp; val = val gốc (không dán). Nhãn box DET_BOX (50 px) như t12.
- Kiểm tra (80 ảnh, 200 + 200 ô, ô thật cùng nền sáng): AUC đĩa tròn 0.957 · mask tế bào + alpha 0.910 · + Poisson 0.894.
- --check N: KIỂM TRA THẬT / GIẢ: N ô 128 px quanh tế bào dán vs N ô quanh tế bào thật cùng lớp; đặc trưng ResNet-18 ImageNet + logistic
  regression, AUC 5 fold (~0.5 = không phân biệt được = không có viền ghép để học vẹt). Ô thật chỉ lấy tế bào nằm trên nền sáng
  >= --min_bright như điều kiện dán (để AUC đo dấu ghép, không đo khác biệt ngữ cảnh). --check_only: chỉ kiểm tra --out có sẵn.

Chạy:  python src/ablation_study/t63_copy_paste.py --n_synth 827 --preview 8 --check 500
       python src/ablation_study/t63_copy_paste.py --out det_yolo_cp_nodis --distractors 0 --n_synth 827     # đối chứng không mồi nhử
Kết quả: <RIVA3_WORK>/<--out>/{images,labels}/{train,val}, data.yaml, manifest.csv, tone.csv, preview/, check.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage
from tqdm import tqdm

from config import WORK, S, DET_BOX, SEED, load_annotations, image_path, load_image, load_mask, to_geom
from geom import dihedral_vec
from t12_det_data import boxes


def disc(p, feather):
    r = np.hypot(*np.meshgrid(np.arange(p) + 0.5 - p / 2, np.arange(p) + 0.5 - p / 2))
    return np.clip((p / 2 - r) / max(feather, 1e-6), 0, 1)                 # 1 ở giữa, giảm tuyến tính về 0 ở mép tròn


def background(x, q=85):
    """Màu nền (3,) = trung bình các pixel có độ sáng >= phân vị q."""
    lum = x.mean(-1)
    return x[lum >= np.percentile(lum, q)].mean(0)


def ink(x, bg):
    return 1 - (x / np.maximum(bg, 1.0)).min(-1)                             # 0 ở nền, lớn ở vùng bắt màu


def nucleus_seed(mpatch, h, r=10):
    """mpatch: instance id của mask nhân trong ô (hoặc None) -> (seed bool, id): nhân chứa tâm / gần tâm nhất (<= r px);
    không có -> (đĩa 6 px, 0)."""
    yy, xx = np.mgrid[:2 * h, :2 * h]
    d = np.hypot(xx + 0.5 - h, yy + 0.5 - h)
    if mpatch is not None:
        near = (mpatch > 0) & (d <= r)
        if near.any():
            sid = mpatch.flat[np.argmin(np.where(near, d, np.inf))]
            return mpatch == sid, sid
    return d <= 6, 0


def cell_mask(patch, bg, seed, a, mpatch=None, sid=0):
    """Vùng bắt màu liên thông với nhân hạt giống; nếu có mask nhân: chỉ giữ pixel có nhân GẦN NHẤT là nhân này (Voronoi quanh các nhân)
    -> tách các tế bào dính nhau ở đường giữa, mặt nạ không lan sang bào tương tế bào bên cạnh."""
    st = ndimage.binary_closing(ink(patch, bg) > a.ink_thr, iterations=2) | seed
    if mpatch is not None and sid and (mpatch > 0).sum() > seed.sum():
        lab_n = np.where(seed, sid, mpatch)
        _, (iy, ix) = ndimage.distance_transform_edt(lab_n == 0, return_indices=True)
        st &= lab_n[iy, ix] == sid                                            # nhân gần nhất của từng pixel
    lab, _ = ndimage.label(st)
    m = np.isin(lab, np.unique(lab[seed & (lab > 0)]))
    return ndimage.binary_dilation(ndimage.binary_fill_holes(m), iterations=a.dilate)


def yolo_lines(p):
    return [f"0 {(x1 + x2) / 2 / S:.7f} {(y1 + y2) / 2 / S:.7f} {(x2 - x1) / S:.7f} {(y2 - y1) / S:.7f}" for x1, y1, x2, y2 in boxes(p, DET_BOX)]


def tone_table(names, out):
    """Vector tông nhuộm (3,) mỗi ảnh = mật độ quang trung bình (-log I / nền) của vùng bắt màu (ảnh lấy mẫu 1/4)."""
    p = out / "tone.csv"
    if p.exists():
        t = pd.read_csv(p, index_col=0)
        if set(names) <= set(t.index):
            return t
    rows = {}
    for f in tqdm(names, desc="tông nhuộm"):
        x = np.asarray(load_image(f), np.float32)[::4, ::4]
        bg = background(x)
        od = -np.log(np.clip(x / bg, 1e-3, 1))
        sel = ink(x, bg) > 0.15
        rows[f] = od[sel].mean(0) if sel.any() else np.zeros(3)
    t = pd.DataFrame.from_dict(rows, orient="index", columns=["od_r", "od_g", "od_b"])
    t.to_csv(p)
    return t


def make_synth(a, out, rng):
    import cv2
    ann = load_annotations()
    ann["gx"], ann["gy"] = to_geom(ann[["x", "y"]].to_numpy()).T
    tr = ann[ann.split == "train"]
    P, h = a.patch, a.patch // 2
    src = tr[tr.class_name.isin(a.classes)]
    src = src[(src.gx >= h) & (src.gx <= S - h) & (src.gy >= h) & (src.gy <= S - h)].reset_index(drop=True)   # ô nguồn trọn trong ảnh
    print("tế bào nguồn:", src.class_name.value_counts().to_dict())
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True); (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for f, g in ann[ann.split == split].groupby("image_filename"):
            link = out / "images" / split / f
            if not link.exists():
                os.symlink(image_path(f), link)
            (out / "labels" / split / (f[:-4] + ".txt")).write_text("\n".join(yolo_lines(g[["gx", "gy"]].to_numpy())) + "\n")
    (out / "preview").mkdir(exist_ok=True)
    bases = sorted(tr.image_filename.unique()); by_img = dict(tuple(tr.groupby("image_filename")))
    src_imgs = sorted(src.image_filename.unique())
    near = None
    if a.tone_k:
        tone = tone_table(bases, out)
        T = tone.loc[src_imgs].to_numpy()
        near = {b: [src_imgs[j] for j in np.argsort(np.linalg.norm(T - tone.loc[b].to_numpy(), axis=1))[:a.tone_k + 1]] for b in bases}
    ring = disc(P, a.feather); ring_bin = ring > 0.5
    rr = np.hypot(*np.meshgrid(np.arange(P) + 0.5 - h, np.arange(P) + 0.5 - h))
    edge = ring_bin & (rr >= h - a.feather / 2 - 6)                           # dải 6 px sát mép trong của vùng dán
    cache, rows = {}, []

    def get(f, mask=False):
        key = (f, mask)
        if key not in cache:
            if len(cache) >= 128:
                cache.pop(next(iter(cache)))
            if not mask:
                cache[key] = np.asarray(load_image(f))
            elif a.cell_mask_dir:
                p = os.path.join(a.cell_mask_dir, f[:-4] + ".npz")
                cache[key] = np.load(p)["mask"] if os.path.exists(p) else None
            else:
                cache[key] = load_mask(f)
        return cache[key]

    def make_mask(patch, bg_s, mp):
        """Mặt nạ dán (P, P) float; None nếu vật thể chạm vành ô (sẽ bị cắt cụt hình cung)."""
        if a.mask == "disc":
            return ring.copy()
        if a.mask == "stain":
            return ring * np.clip((ink(patch, bg_s) - 0.12) / 0.18, 0, 1)
        if a.cell_mask_dir and mp is not None and mp[h, h] > 0:
            m = mp == mp[h, h]
        else:
            seed, sid = nucleus_seed(mp, h)
            m = cell_mask(patch, bg_s, seed, a, mp, sid)
        if (m & edge).sum() > 0.05 * edge.sum():
            return None
        return (m & ring_bin).astype(np.float32)

    prep, no_mask = {}, 0                                                     # TÍNH SẴN 1 lần cho mọi tế bào nguồn: (ô uint8, mặt nạ, nền)
    for f, g in tqdm(src.groupby("image_filename"), desc="ô nguồn"):
        im_s, mk = get(f), (get(f, mask=True) if a.mask == "cell" else None)
        no_mask += a.mask == "cell" and mk is None
        for i, c in zip(g.index, g.itertuples()):
            sx, sy = int(np.floor(c.gx)), int(np.floor(c.gy))
            patch = im_s[sy - h:sy + h, sx - h:sx + h].astype(np.float32); bg_s = background(patch)
            m = make_mask(patch, bg_s, None if mk is None else mk[sy - h:sy + h, sx - h:sx + h])
            if m is not None:
                prep[i] = (patch.astype(np.uint8), m, bg_s)
    if no_mask:
        print(f"CẢNH BÁO: {no_mask}/{src.image_filename.nunique()} ảnh nguồn KHÔNG có mask nhân (kiểm tra RIVA_MASK_DIR) -> không tách được "
              "tế bào dính nhau, phần lớn tế bào sẽ bị loại vì chạm vành ô")
    ok = np.isin(np.arange(len(src)), list(prep))
    print("ô nguồn dùng được (không chạm vành):", src[ok].class_name.value_counts().to_dict(), "/", src.class_name.value_counts().to_dict())
    src_by = {(f, k): np.flatnonzero(ok & (src.image_filename.to_numpy() == f) & (src.class_name.to_numpy() == k)) for f in src_imgs for k in a.classes}

    for n in tqdm(range(a.n_synth), desc="ảnh tổng hợp"):
        base = bases[rng.integers(len(bases))]
        img = np.array(load_image(base), np.uint8)
        pts = by_img[base][["gx", "gy"]].to_numpy().tolist(); n_orig = len(pts); occ = []   # occ: tâm mồi nhử (không nhãn)
        pool = [f for f in (near[base] if near else src_imgs) if f != base]
        n_cell = int(rng.integers(a.per_img[0], a.per_img[1] + 1))
        jobs = ["cell"] * n_cell + ["mồi"] * int(round(a.distractors * n_cell))
        for job in rng.permutation(jobs):
            want = a.classes[rng.integers(len(a.classes))]                   # LỚP chọn đều MỘT lần cho mỗi ô (SCC lớn hay bị loại vì chạm vành)
            cpool = [f for f in pool if len(src_by[(f, want)])] or [f for f in src_imgs if f != base and len(src_by[(f, want)])]
            for _try in range(150 if job == "cell" else 200):
                sf = (cpool if job == "cell" else pool)[rng.integers(len(cpool if job == "cell" else pool))]
                if job == "cell":
                    idx = src_by[(sf, want)]
                    i = int(idx[rng.integers(len(idx))]); c = src.iloc[i]
                    cg, cls = (c.gx, c.gy), c.class_name
                else:                                                        # mồi nhử: VẬT BẮT MÀU không nhãn, cách mọi GT > 48 px
                    cg = tuple(rng.uniform(h, S - h, 2)); cls = "mồi"
                    if np.min(np.hypot(*(by_img[sf][["gx", "gy"]].to_numpy() - cg).T)) <= 48:
                        continue
                    cx0, cy0 = int(cg[0]), int(cg[1]); im_s = get(sf).astype(np.float32)
                    if ink(im_s[cy0 - 6:cy0 + 6, cx0 - 6:cx0 + 6], background(im_s[cy0 - h:cy0 + h, cx0 - h:cx0 + h])).mean() < a.ink_thr * 1.5:
                        continue                                             # tâm ô phải nằm trên vật thể (tế bào viêm, mảnh vụn, ...)
                tx, ty = rng.uniform(h + 2, S - h - 2, 2)
                if pts + occ and np.min(np.hypot(*(np.array(pts + occ) - [tx, ty]).T)) < a.min_dist:
                    continue
                dx, dy = int(np.floor(tx)), int(np.floor(ty))
                dst = img[dy - h:dy + h, dx - h:dx + h].astype(np.float32)
                bg_d = background(dst)
                if bg_d.mean() < a.min_bright:                               # nền đích quá tối -> chỗ khác
                    continue
                sx, sy = int(np.floor(cg[0])), int(np.floor(cg[1]))        # ô nguồn [sx - h, sx + h): tâm hình học = (sx, sy)
                if job == "cell":
                    patch, m, bg_s = prep[i]; patch = patch.astype(np.float32)
                else:
                    patch = get(sf)[sy - h:sy + h, sx - h:sx + h].astype(np.float32); bg_s = background(patch)
                    mk = get(sf, mask=True) if a.mask == "cell" else None
                    m = make_mask(patch, bg_s, None if mk is None else mk[sy - h:sy + h, sx - h:sx + h])
                    if m is None:
                        continue
                k = int(rng.integers(8))                                     # cùng phép cho ô và mặt nạ (quy ước geom.dihedral_img)
                patch, m = np.rot90(patch, k % 4), np.rot90(m, k % 4)
                if k >= 4:
                    patch, m = patch[:, ::-1], m[:, ::-1]
                patch = np.clip(patch * (bg_d / np.maximum(bg_s, 1.0)), 0, 255)  # chỉnh màu theo nền đích
                v = dihedral_vec([cg[0] - sx, cg[1] - sy], k)[0]
                if a.poisson and a.mask != "disc":
                    mb = (m > 0.5).astype(np.uint8) * 255
                    mb[:2] = 0; mb[-2:] = 0; mb[:, :2] = 0; mb[:, -2:] = 0
                    x0, y0, w, hh = cv2.boundingRect(mb)
                    if w < 4 or hh < 4:
                        continue
                    ctr = (dx - h + x0 + w // 2, dy - h + y0 + hh // 2)       # seamlessClone đặt tâm hộp bao của mặt nạ tại ctr
                    img = cv2.seamlessClone(np.ascontiguousarray(patch.round().astype(np.uint8)), img, mb, ctr, cv2.NORMAL_CLONE)
                else:
                    al = (ndimage.gaussian_filter(m, a.sigma) if a.mask == "cell" else m)[..., None]
                    img[dy - h:dy + h, dx - h:dx + h] = np.clip(al * patch + (1 - al) * dst, 0, 255).round().astype(np.uint8)
                cx, cy = dx + v[0], dy + v[1]                                # tâm tế bào sau dán (toạ độ hình học)
                (pts if job == "cell" else occ).append([cx, cy])             # mồi nhử: dán y hệt nhưng KHÔNG có nhãn
                rows.append(dict(image=f"cp_{n:05d}.png", base=base, src=sf, cls=cls, x=cx, y=cy, k=k))
                break
        name = f"cp_{n:05d}"
        im = Image.fromarray(img)
        im.save(out / "images" / "train" / f"{name}.png")
        (out / "labels" / "train" / f"{name}.txt").write_text("\n".join(yolo_lines(np.array(pts))) + "\n")
        if n < a.preview:
            d = ImageDraw.Draw(im)
            for i, (x, y) in enumerate(pts):
                col, w = ((0, 160, 0), 2) if i < n_orig else ((220, 0, 0), 3)
                d.ellipse([x - 25, y - 25, x + 25, y + 25], outline=col, width=w)
            for x, y in occ:
                d.ellipse([x - 25, y - 25, x + 25, y + 25], outline=(230, 180, 0), width=3)
            im.save(out / "preview" / f"{name}.png")
    m = pd.DataFrame(rows); m.to_csv(out / "manifest.csv", index=False, float_format="%.3f")
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: cell\n")
    print(f"{a.n_synth} ảnh tổng hợp, {len(m)} ô dán ({m.cls.value_counts().to_dict()}) -> {out / 'data.yaml'} | xem {out / 'preview'}")


def check(a, out, rng):
    """AUC phân biệt ô quanh tế bào DÁN với ô quanh tế bào THẬT cùng lớp (ResNet-18 ImageNet + logistic regression, 5 fold)."""
    import torch
    import torchvision
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    h = 64
    man = pd.read_csv(out / "manifest.csv")
    ann = load_annotations(); ann["gx"], ann["gy"] = to_geom(ann[["x", "y"]].to_numpy()).T
    real = ann[(ann.split == "train") & ann.class_name.isin(a.classes)]
    fake = man[(man.cls != "mồi") & man.x.between(h, S - h) & man.y.between(h, S - h)]
    real = real[real.gx.between(h, S - h) & real.gy.between(h, S - h)]
    cut = lambda x, xx, yy: x[int(yy) - h:int(yy) + h, int(xx) - h:int(xx) + h]
    rc = []                                                                   # ô thật: chỉ giữ ô có nền sáng như điều kiện dán (khử lệch ngữ cảnh)
    for f, g in real.groupby("image_filename"):
        x = np.asarray(load_image(f))
        rc += [c for c in (cut(x, xx, yy) for xx, yy in zip(g.gx, g.gy)) if not a.check_match or background(c.astype(np.float32)).mean() >= a.min_bright]
    n = min(a.check, len(fake), len(rc))
    fake = fake.iloc[rng.choice(len(fake), n, replace=False)]
    crops = []
    for f, g in fake.groupby("image"):
        x = np.asarray(Image.open(out / "images" / "train" / f).convert("RGB"))
        crops += [cut(x, xx, yy) for xx, yy in zip(g.x, g.y)]
    crops += [rc[i] for i in rng.choice(len(rc), n, replace=False)]
    y = np.r_[np.ones(n), np.zeros(n)]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity(); net = net.to(dev).eval()
    mean, std = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    feats = []
    with torch.no_grad():
        for i in range(0, len(crops), 64):
            t = torch.from_numpy(np.stack(crops[i:i + 64])).permute(0, 3, 1, 2).float() / 255
            t = torch.nn.functional.interpolate(t, size=224, mode="bilinear", antialias=True)
            feats.append(net(((t - mean) / std).to(dev)).cpu().numpy())
    X = np.concatenate(feats)
    p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)), X, y, cv=5, method="predict_proba")[:, 1]
    auc = float(roc_auc_score(y, p))
    (out / "check.json").write_text(json.dumps(dict(out=str(out), n_per_side=int(n), auc_real_vs_fake=auc), indent=1))
    print(f"KIỂM TRA THẬT / GIẢ ({n} + {n} ô): AUC {auc:.3f}  (0.5 = không phân biệt được; càng gần 1 càng lộ dấu ghép)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="det_yolo_cp", help="thư mục ra trong RIVA3_WORK")
    ap.add_argument("--classes", nargs="+", default=["SCC", "ENDO"]); ap.add_argument("--n_synth", type=int, default=827)
    ap.add_argument("--per_img", type=int, nargs=2, default=[3, 8], help="số tế bào dán mỗi ảnh: [min, max]")
    ap.add_argument("--patch", type=int, default=192); ap.add_argument("--feather", type=float, default=16.0)
    ap.add_argument("--mask", choices=["cell", "stain", "disc"], default="cell"); ap.add_argument("--cell_mask_dir", default="")
    ap.add_argument("--ink_thr", type=float, default=0.15); ap.add_argument("--dilate", type=int, default=3)
    ap.add_argument("--poisson", action="store_true", help="hoà bằng Poisson (mặc định alpha mờ: Poisson làm phai màu tế bào)")
    ap.add_argument("--no_poisson", dest="poisson", action="store_false"); ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--distractors", type=float, default=1.0, help="số ô MỒI NHỬ không nhãn = tỉ lệ x số tế bào dán (0 = tắt)")
    ap.add_argument("--tone_k", type=int, default=50, help="chọn nguồn trong k ảnh cùng tông nhuộm nhất (0 = tắt)")
    ap.add_argument("--min_dist", type=float, default=40.0); ap.add_argument("--min_bright", type=float, default=200.0)
    ap.add_argument("--preview", type=int, default=8)
    ap.add_argument("--check", type=int, default=0, help="số ô mỗi phía cho kiểm tra thật / giả (0 = bỏ qua)")
    ap.add_argument("--check_only", action="store_true")
    ap.add_argument("--no_check_match", dest="check_match", action="store_false", help="không lọc ô thật theo độ sáng nền")
    a = ap.parse_args()
    out = WORK / a.out; out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    if not a.check_only:
        make_synth(a, out, rng)
    if a.check or a.check_only:
        check(a, out, np.random.default_rng(SEED + 1))
