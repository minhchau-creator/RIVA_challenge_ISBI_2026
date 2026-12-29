"""T153 — thăm dò NuClick (MONAI bundle pathology_nuclick_annotation, Apache-2.0) làm "point prompt -> mask nhân" thay CellposeSAM.

NuClick: BasicUNet 2D, vào 5 kênh 128x128 = RGB (0..255 -> -1..1) + bản đồ click DƯƠNG (1 điểm = nhân cần tách)
+ bản đồ click "nhân khác" (điểm các nhân lân cận, để model không nuốt sang hàng xóm); ra 1 kênh sigmoid > 0.5.
Train trên CoNSeP (H&E, 40x) -> RIVA (Pap) là lệch miền: script này đo xem có dùng được không, KHÔNG train gì.

Đo trên N ảnh val, tại mọi điểm GT:
  (1) phủ: tỉ lệ điểm NuClick ra mask khác rỗng; diện tích (px) theo lớp
  (2) khớp CellposeSAM: Dice(NuClick, nhân CellposeSAM chứa điểm) — chỉ tính khi CellposeSAM có nhân ở đó
  (3) độ nhạy dịch click: Dice(NuClick(click lệch d px), NuClick(click đúng GT)), d = 4 8 12 16 24
      -> nếu Dice giảm rõ theo d thì "điểm có nằm trong nhân thật không" (ý thầy) đo được bằng NuClick
  (4) ảnh chồng: viền NuClick (xanh lá), CellposeSAM (đỏ), điểm GT (vàng) cho K ảnh đầu
Chạy (env riva, cần monai + bundle):
  python src/experiments/t153_nuclick_probe.py --bundle ~/riva/monai_bundles/pathology_nuclick_annotation --n_img 20 --scales 1 0.75 0.5
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ANN_DIR, OUT, CLASSES, load_image, load_mask, to_geom   # noqa: E402

PS = 128
SHIFTS = [4, 8, 12, 16, 24]


def load_model(bundle, dev):
    from monai.networks.nets import BasicUNet
    pts = sorted(Path(bundle).expanduser().rglob("model.pt")) + sorted(Path(bundle).expanduser().rglob("*.pt"))
    assert pts, f"không thấy model.pt trong {bundle}"
    sd = torch.load(pts[0], map_location="cpu")
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    if not isinstance(sd, dict):                                            # TorchScript / cả module
        sd = sd.state_dict()
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    net = BasicUNet(spatial_dims=2, in_channels=5, out_channels=1, features=(32, 64, 128, 256, 512, 32))
    miss = net.load_state_dict(sd, strict=False)
    print(f"model: {pts[0]} | thiếu {len(miss.missing_keys)} khoá, thừa {len(miss.unexpected_keys)} khoá", flush=True)
    assert not miss.missing_keys, miss.missing_keys[:5]
    return net.to(dev).eval()


def make_input(img, c, others, s, norm):
    """Patch 128x128 quanh tâm c (toạ độ ảnh gốc), ảnh thu phóng s (s < 1 = thu nhỏ: nhân RIVA to hơn CoNSeP).
    Trả về tensor (5, 128, 128) và hàm đưa mask 128x128 về toạ độ ảnh gốc."""
    src = PS / s; x0, y0 = c[0] - src / 2, c[1] - src / 2
    # lấy mẫu song tuyến bằng grid_sample (tâm không nguyên, ngoài biên = trắng)
    H, W = img.shape[:2]; g = (np.arange(PS) + 0.5) / s
    gx, gy = np.meshgrid(x0 + g - 0.5, y0 + g - 0.5)
    grid = torch.from_numpy(np.stack([gx / (W - 1) * 2 - 1, gy / (H - 1) * 2 - 1], -1)[None]).float()
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float()
    p = F.grid_sample(t, grid, mode="bilinear", padding_mode="border", align_corners=True)[0]
    p = p / 127.5 - 1 if norm == "pm1" else p / 255.0
    pos = torch.zeros(1, PS, PS); neg = torch.zeros(1, PS, PS)
    def put(m, xy):
        u, v = int((xy[0] - x0) * s), int((xy[1] - y0) * s)
        if 0 <= u < PS and 0 <= v < PS:
            m[0, v, u] = 1.0
    put(pos, c)
    for o in others:
        put(neg, o)
    return torch.cat([p, pos, neg], 0), (x0, y0, src)


def to_full(m, geo, shape):
    """mask 128x128 (bool) -> danh sách pixel (yy, xx) trong ảnh gốc."""
    x0, y0, src = geo; s = PS / src
    yy, xx = np.nonzero(m)
    if not len(yy):
        return np.zeros(0, int), np.zeros(0, int)
    # mỗi pixel patch phủ 1/s pixel gốc -> lấy mẫu dày rồi làm tròn
    k = max(1, int(np.ceil(1 / s)))
    off = (np.arange(k) + 0.5) / k
    fy, fx = np.broadcast_arrays(y0 + (yy[:, None, None] + off[None, :, None]) / s, x0 + (xx[:, None, None] + off[None, None, :]) / s)
    fy, fx = fy.ravel(), fx.ravel()
    fy, fx = np.floor(fy).astype(int), np.floor(fx).astype(int)
    ok = (fy >= 0) & (fy < shape[0]) & (fx >= 0) & (fx < shape[1])
    return fy[ok], fx[ok]


def keep_cc(m):
    lab, n = ndi.label(m)
    if n <= 1:
        return m
    c = lab[PS // 2, PS // 2]
    if c == 0:
        c = 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1))))
    return lab == c


def dice(a, b):
    sa, sb = len(a), len(b)
    if sa + sb == 0:
        return np.nan
    return 2 * len(a & b) / (sa + sb)


def run(net, dev, batch, bs=64):
    out = []
    with torch.no_grad():
        for i in range(0, len(batch), bs):
            x = torch.stack(batch[i:i + bs]).to(dev)
            out.append((torch.sigmoid(net(x))[:, 0] > 0.5).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, PS, PS), bool)


def main(a):
    dev = torch.device("cuda" if torch.cuda.is_available() and a.device == "cuda" else "cpu")
    net = load_model(a.bundle, dev); t0 = time.time()
    gt = pd.read_csv(ANN_DIR / "val.csv"); names = sorted(gt.image_filename.unique())[:a.n_img]
    od = OUT / "t153_nuclick"; od.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0); rows = []
    for ii, name in enumerate(names):
        img = np.asarray(load_image(name)); cp = load_mask(name)
        cp = np.zeros(img.shape[:2], np.int32) if cp is None else np.asarray(cp).astype(np.int32)
        g = gt[gt.image_filename == name]; xy = to_geom(g[["x", "y"]].to_numpy()); cls = g["class"].to_numpy().astype(int)
        for s in a.scales:
            batch, geos, meta = [], [], []
            for j, c in enumerate(xy):
                others = [o for k, o in enumerate(xy) if k != j and np.hypot(*(o - c)) > 6]
                x, geo = make_input(img, c, others, s, a.norm); batch.append(x); geos.append(geo); meta.append((j, 0, 0.0))
                for d in SHIFTS:                                            # click lệch d px, cùng "nhân khác"
                    th = rng.uniform(0, 2 * np.pi); cc = c + d * np.array([np.cos(th), np.sin(th)])
                    x, geo = make_input(img, cc, others, s, a.norm); batch.append(x); geos.append(geo); meta.append((j, d, th))
            M = run(net, dev, batch)
            full = {}
            for m, geo, (j, d, _) in zip(M, geos, meta):
                fy, fx = to_full(keep_cc(m), geo, img.shape[:2]); full[(j, d)] = set(zip(fy.tolist(), fx.tolist()))
            for j, c in enumerate(xy):
                ref = full[(j, 0)]; u, v = int(round(c[0])), int(round(c[1]))
                lid = cp[min(max(v, 0), cp.shape[0] - 1), min(max(u, 0), cp.shape[1] - 1)]
                if lid == 0:                                                # nhân CellposeSAM gần nhất trong 6 px
                    y1, y2, x1, x2 = max(v - 6, 0), v + 7, max(u - 6, 0), u + 7; w = cp[y1:y2, x1:x2]
                    ids, cnt = np.unique(w[w > 0], return_counts=True); lid = ids[np.argmax(cnt)] if len(ids) else 0
                cps = set()
                if lid:
                    yy, xx = np.nonzero(cp == lid); cps = set(zip(yy.tolist(), xx.tolist()))
                r = dict(image=name, scale=s, cls=CLASSES[cls[j]], area_nc=len(ref), area_cp=len(cps) if lid else np.nan,
                         dice_cp=dice(ref, cps) if lid else np.nan, in_nc=float((v, u) in ref))
                for d in SHIFTS:
                    r[f"d{d}"] = dice(full[(j, d)], ref) if ref else np.nan
                rows.append(r)
            if ii < a.overlay and s == a.scales[0]:
                ov = img.copy(); m_nc = np.zeros(img.shape[:2], bool)
                for j in range(len(xy)):
                    if full[(j, 0)]:
                        yy, xx = zip(*full[(j, 0)]); m_nc[list(yy), list(xx)] = True
                b_nc = m_nc ^ ndi.binary_erosion(m_nc, iterations=1)
                b_cp = (cp > 0) & ((cp != ndi.grey_erosion(cp, size=3)) | (cp != ndi.grey_dilation(cp, size=3)))
                ov[b_cp] = (255, 0, 0); ov[b_nc] = (0, 220, 0)
                for c in xy:
                    u, v = int(round(c[0])), int(round(c[1])); ov[max(v - 2, 0):v + 3, max(u - 2, 0):u + 3] = (255, 230, 0)
                Image.fromarray(ov).save(od / f"overlay_{Path(name).stem}_s{s:g}.png")
        print(f"   {ii + 1}/{len(names)} ảnh, {len(rows)} dòng ({(time.time() - t0) / 60:.1f} phút)", flush=True)
    R = pd.DataFrame(rows); R.to_csv(od / "probe.csv", index=False)
    pd.set_option("display.width", 200); dcols = [f"d{d}" for d in SHIFTS]
    for s, r in R.groupby("scale"):
        print(f"\n===== scale {s:g} ({len(r)} điểm GT) =====")
        print(f"NuClick ra mask: {(r.area_nc > 0).mean():.1%} | click nằm trong mask: {r.in_nc.mean():.1%} | "
              f"CellposeSAM có nhân tại điểm: {r.area_cp.notna().mean():.1%}")
        print(f"Dice(NuClick, CellposeSAM) trung vị {r.dice_cp.median():.3f}, TB {r.dice_cp.mean():.3f} (chỉ điểm CellposeSAM có nhân)")
        print("Dice khi dịch click d px so với click đúng (TB):", "  ".join(f"d{d}={r[f'd{d}'].mean():.3f}" for d in SHIFTS))
        t = r.groupby("cls").agg(n=("area_nc", "size"), nc_ok=("area_nc", lambda x: (x > 0).mean()), area_nc=("area_nc", "median"),
                                 area_cp=("area_cp", "median"), dice_cp=("dice_cp", "median"), **{c: (c, "mean") for c in dcols})
        print(t.round(3).to_string())
    print(f"\n-> {od}/probe.csv, overlay_*.png ({min(a.overlay, len(names))} ảnh)")
    print("=== DONE t153", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True, help="thư mục bundle (chứa models/model.pt)")
    ap.add_argument("--n_img", type=int, default=20); ap.add_argument("--overlay", type=int, default=6)
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 0.75, 0.5], help="thu phóng ảnh trước khi cắt patch 128 (nhân RIVA to hơn CoNSeP -> thử < 1)")
    ap.add_argument("--norm", choices=["pm1", "01"], default="pm1", help="chuẩn hoá RGB: pm1 = 0..255 -> -1..1 (như bundle)")
    ap.add_argument("--device", default="cuda")
    main(ap.parse_args())
