"""T132 · PHÁT HIỆN + PHÂN LOẠI BẠCH CẦU / TẾ BÀO NỀN trên ảnh RIVA bằng CellViT++ (pretrained, KHÔNG fine-tune) — bước 1 của ý tưởng
'INFL khác ASCUS / LSIL ở NGỮ CẢNH VIÊM (bạch cầu đa nhân trung tính, đại thực bào, mảnh vụn)'.
Mỗi nhân CellViT tìm được -> tâm, diện tích, lớp PanNuke (viêm / chết / biểu mô ...), xác suất 6 lớp Lizard (TRUNG TÍNH, biểu mô, lympho, tương bào, ÁI TOAN,
mô liên kết) và 7 lớp NuCLS (…, ĐẠI THỰC BÀO, lympho, tương bào …) từ token của chính nhân đó (bộ phân loại tuyến tính có sẵn của CellViT++).
CẢNH BÁO: CellViT++ học trên mô H&E, RIVA là phết Pap -> PHẢI XEM ẢNH overlay (--vis) trước khi tin vào lớp bạch cầu.
Ra: <WORK>/wbc_cells_<model>.csv ; <OUT>/t132_wbc_vis/<ảnh>.png (vòng tròn màu theo lớp Lizard + dấu x đại thực bào NuCLS + điểm GT RIVA).
Chạy (env cellvit):  python -u src/ablation_study/t132_cellvit_wbc.py --splits val --vis 12 [--model SAM|HIPT] [--limit 0]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, ANN_DIR, CLASSES, images_of, load_image, to_geom   # noqa: E402

LIZ = ["Neutrophil", "Epithelial", "Lymphocyte", "Plasma", "Eosinophil", "Connective"]
NUC = ["TumorNonMit", "TumorMit", "Stromal", "Macrophage", "Lymphocyte", "Plasma", "Other"]
PAN = {0: "Background", 1: "Neoplastic", 2: "Inflammatory", 3: "Connective", 4: "Dead", 5: "Epithelial"}


def load(model_name, dev):
    from torchvision import transforms as T
    from cellvit.models.cell_segmentation.cellvit_256 import CellViT256
    from cellvit.models.cell_segmentation.cellvit_sam import CellViTSAM
    from cellvit.models.classifier.linear_classifier import LinearClassifier
    from cellvit.utils.cache_models import cache_cellvit_sam_h, cache_cellvit_256, cache_classifier
    from cellvit.utils.tools import unflatten_dict
    ck = torch.load(cache_cellvit_sam_h() if model_name == "SAM" else cache_cellvit_256(), map_location="cpu", weights_only=False)
    rc = unflatten_dict(ck["config"], ".")
    if ck["arch"] == "CellViTSAM":
        m = CellViTSAM(model_path=None, num_nuclei_classes=rc["data"]["num_nuclei_classes"], num_tissue_classes=rc["data"]["num_tissue_classes"],
                       vit_structure=rc["model"]["backbone"], regression_loss=rc["model"].get("regression_loss", False))
    else:
        m = CellViT256(model256_path=None, num_nuclei_classes=rc["data"]["num_nuclei_classes"], num_tissue_classes=rc["data"]["num_tissue_classes"],
                       regression_loss=rc["model"].get("regression_loss", False))
    print("[t132] model:", m.load_state_dict(ck["model_state_dict"]), flush=True); m.eval().to(dev)
    nz = rc.get("transformations", {}).get("normalize", {}); tf = T.Compose([T.ToTensor(), T.Normalize(nz.get("mean", (0.5,) * 3), nz.get("std", (0.5,) * 3))])
    cdir = cache_classifier() / ("sam-h" if model_name == "SAM" else "vit256"); heads = {}
    for nm in ("lizard", "nucls_main"):
        c = torch.load(cdir / f"{nm}.pth", map_location="cpu", weights_only=False); r = unflatten_dict(c["config"], ".")
        h = LinearClassifier(embed_dim=c["model_state_dict"]["fc1.weight"].shape[1], hidden_dim=r["model"].get("hidden_dim", 100), num_classes=r["data"]["num_classes"], drop_rate=0)
        h.load_state_dict(c["model_state_dict"]); heads[nm] = h.eval().to(dev)
        print(f"[t132] bộ phân loại {nm}: {r['data']['label_map']}", flush=True)
    return m, tf, heads, rc, bool(rc["training"].get("mixed_precision", False))


def polygon_area(c):
    c = np.asarray(c, float)
    return 0.5 * abs(np.dot(c[:, 0], np.roll(c[:, 1], 1)) - np.dot(c[:, 1], np.roll(c[:, 0], 1))) if len(c) >= 3 else 0.0


@torch.no_grad()
def main(a):
    from cellvit.inference.postprocessing_numpy import DetectionCellPostProcessor
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m, tf, heads, rc, amp = load(a.model, dev); ps = m.patch_size
    post = DetectionCellPostProcessor(wsi=None, nr_types=rc["data"]["num_nuclei_classes"], classifier=None, binary=False)
    names = [n for s in a.splits for n in images_of(s)]; names = names[: a.limit] if a.limit else names
    rows, t0 = [], time.time()
    for k, f in enumerate(names):
        im = load_image(f)
        if a.pseudo_he:                                                        # Pap -> 'giả H&E': kênh hematoxylin (nhân, tách màu HED, trừ nền) + eosin tỉ lệ mật độ quang bào tương
            from skimage.color import rgb2hed, hed2rgb
            hed = rgb2hed(im); h = np.clip(hed[..., 0] - np.percentile(hed[..., 0], 10), 0, None)
            od = -np.log(np.clip(im.astype(float).mean(-1) / 255, 1e-3, 1)); e = np.clip(od - 0.08, 0, None) * 0.35
            im = (np.clip(hed2rgb(np.stack([h * a.h_gain, e, np.zeros_like(h)], -1)), 0, 1) * 255).astype(np.uint8)
        if a.upscale != 1:                                                     # RIVA có thể ở độ phóng đại thấp hơn 40x của CellViT -> phóng ảnh trước khi đưa vào
            from PIL import Image
            H0, W0 = im.shape[:2]; im = np.asarray(Image.fromarray(im).resize((int(W0 * a.upscale) // 16 * 16, int(H0 * a.upscale) // 16 * 16), Image.BICUBIC))
        recs, toks = [], []; Hs, Ws = im.shape[:2]; T_ = 1024; M_ = 64
        ys = [0] if Hs <= T_ else list(range(0, Hs - T_, T_ - 2 * M_)) + [Hs - T_]; xs = [0] if Ws <= T_ else list(range(0, Ws - T_, T_ - 2 * M_)) + [Ws - T_]
        for oy in ys:
            for ox in xs:                                                      # ô 1024 chồng mép 2·64 px; giữ nhân có tâm trong vùng LÕI của ô (không trùng giữa các ô)
                tile = im[oy:oy + T_, ox:ox + T_]; x = tf(tile).unsqueeze(0).to(dev)
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp and dev.type == "cuda"):
                    p = m.forward(x, retrieve_tokens=True)
                p = {kk: v.float() for kk, v in p.items()}
                p["nuclei_binary_map"] = F.softmax(p["nuclei_binary_map"], 1).permute(0, 2, 3, 1); p["nuclei_type_map"] = F.softmax(p["nuclei_type_map"], 1).permute(0, 2, 3, 1)
                p["hv_map"] = p["hv_map"].permute(0, 2, 3, 1)
                _, cells = post.post_process_batch({kk: v.cpu() for kk, v in p.items() if kk != "tokens"}); cells = cells[0]; tok = p["tokens"][0]
                lo_y, hi_y = (0 if oy == 0 else M_), (T_ if oy + T_ >= Hs else T_ - M_); lo_x, hi_x = (0 if ox == 0 else M_), (T_ if ox + T_ >= Ws else T_ - M_)
                for c in cells.values():
                    cx, cy = float(c["centroid"][0]), float(c["centroid"][1])
                    if c["type"] == 0 or not (lo_x <= cx < hi_x and lo_y <= cy < hi_y):
                        continue
                    bb = np.asarray(c["bbox"], float) / ps; r0, c0 = np.floor(bb[0]).astype(int); r1, c1 = np.ceil(bb[1]).astype(int)
                    toks.append(tok[:, r0:max(r1, r0 + 1), c0:max(c1, c0 + 1)].flatten(1).mean(1))
                    recs.append((f, (cx + ox + 0.5) / a.upscale, (cy + oy + 0.5) / a.upscale, polygon_area(c["contour"]) / a.upscale ** 2, PAN.get(int(c["type"]), str(c["type"])), float(c["type_prob"])))
                del p
        if not recs:
            continue
        T_ = torch.stack(toks)
        pl = F.softmax(heads["lizard"](T_), 1).cpu().numpy(); pn = F.softmax(heads["nucls_main"](T_), 1).cpu().numpy()
        for r, a_, b_ in zip(recs, pl, pn):
            rows.append((*r, *a_, *b_))
        if (k + 1) % a.log_every == 0 or k + 1 == len(names):
            print(f"[t132] {k + 1}/{len(names)} ảnh | {len(rows) / (k + 1):.0f} nhân / ảnh | {(time.time() - t0) / 60:.1f} phút", flush=True)
    cols = ["image_filename", "x", "y", "area", "pannuke", "pannuke_p"] + [f"liz_{c}" for c in LIZ] + [f"nuc_{c}" for c in NUC]
    d = pd.DataFrame(rows, columns=cols); d["liz"] = np.array(LIZ)[d[[f"liz_{c}" for c in LIZ]].to_numpy().argmax(1)]
    d["nuc"] = np.array(NUC)[d[[f"nuc_{c}" for c in NUC]].to_numpy().argmax(1)]
    out = WORK / f"wbc_cells_{a.tag}.csv"; d.to_csv(out, index=False, float_format="%.4f")
    n = d.image_filename.nunique()
    print(f"\n-> {out}: {len(d)} nhân, {n} ảnh ({len(d) / max(n, 1):.0f} / ảnh)\nLizard / ảnh: " + ", ".join(f"{c} {v / n:.1f}" for c, v in d.liz.value_counts().items())
          + "\nNuCLS / ảnh: " + ", ".join(f"{c} {v / n:.1f}" for c, v in d.nuc.value_counts().items()) + "\nPanNuke / ảnh: " + ", ".join(f"{c} {v / n:.1f}" for c, v in d.pannuke.value_counts().items()), flush=True)
    if a.vis:
        vis(d, names[: a.vis], a.tag)


def vis(d, names, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    col = {"Neutrophil": "#e34948", "Eosinophil": "#eda100", "Lymphocyte": "#2a78d6", "Plasma": "#6250d6", "Epithelial": "#1baf7a", "Connective": "#8f8e88"}
    gt = pd.concat([pd.read_csv(ANN_DIR / f"{s}.csv") for s in ("train", "val") if (ANN_DIR / f"{s}.csv").exists()])
    od = OUT / "t132_wbc_vis" / tag; od.mkdir(parents=True, exist_ok=True)
    for f in names:
        img = load_image(f); g = d[d.image_filename == f]; fig, ax = plt.subplots(figsize=(13, 13)); ax.imshow(img); ax.axis("off")
        for c, cc in col.items():
            s = g[g.liz == c]; ax.scatter(s.x, s.y, s=90, facecolors="none", edgecolors=cc, linewidths=1.6)
        mq = g[g.nuc == "Macrophage"]; ax.scatter(mq.x, mq.y, s=70, marker="x", c="black", linewidths=1.8)
        t = gt[gt.image_filename == f]
        if len(t):
            xy = to_geom(t[["x", "y"]].to_numpy())
            for (x_, y_), c_ in zip(xy, t["class"]):
                ax.text(x_ + 8, y_ - 8, CLASSES[int(c_)], fontsize=9, color="white", fontweight="bold", bbox=dict(fc="black", alpha=0.55, pad=1, lw=0))
        hd = [Line2D([], [], marker="o", ls="", mfc="none", mec=c, mew=2, ms=10, label=k) for k, c in col.items()] + [Line2D([], [], marker="x", ls="", c="black", mew=2, ms=9, label="Macrophage (NuCLS)")]
        ax.legend(handles=hd, loc="upper right", fontsize=10, framealpha=0.85)
        ax.set_title(f"{f}: CellViT++ (Lizard) trên ảnh Pap — nhãn trắng = GT RIVA", fontsize=12)
        fig.savefig(od / f"{Path(f).stem}.png", dpi=80, bbox_inches="tight"); plt.close(fig)
    print(f"-> {od} ({len(names)} ảnh overlay)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--splits", nargs="+", default=["val"]); ap.add_argument("--model", choices=["SAM", "HIPT"], default="SAM")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--vis", type=int, default=12)
    ap.add_argument("--pseudo_he", action="store_true", help="đổi ảnh Pap sang dạng giống H&E (chỉ giữ kênh hematoxylin + nền eosin) trước khi suy luận")
    ap.add_argument("--h_gain", type=float, default=1.0); ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--tag", default="sam", help="tên lần chạy -> wbc_cells_<tag>.csv, t132_wbc_vis/<tag>/")
    ap.add_argument("--upscale", type=float, default=1.0, help="phóng ảnh trước khi suy luận (ví dụ 2 nếu RIVA ~20x); toạ độ / diện tích tự đổi về ảnh gốc")
    main(ap.parse_args())
