"""PHÂN TÍCH · LoRA làm UNI2-h CHÚ Ý vào đâu, theo từng lớp (GPU ~10 phút, T4 được). Cần: UNI2-h, checkpoint v5 (<save>/fold<f>.pt), mask CellposeSAM (stage 0).
Cùng một tế bào GT của VAL (model fold chưa thấy val) đi qua 2 lần: (a) UNI2-h GỐC (LoRA tắt: B = 0, không scale embedding), (b) UNI2-h + LoRA (checkpoint).
1) ATTENTION của token CLS tới 256 mảnh ảnh (khối cuối, trung bình 4 khối cuối, TB các head) -> chia theo VÙNG của mask CellposeSAM trong crop:
   nhân TRUNG TÂM · vành quanh nhân (bào tương sát nhân, đến 1,5 lần bán kính, tối thiểu 15 px) · nhân KHÁC (hàng xóm) · phần còn lại (nền, bào tương xa).
   Báo % attention mỗi vùng (gốc -> LoRA) và hệ số làm giàu = % attention / % diện tích (> 1 = chú ý nhiều hơn mức diện tích).
2) THÔNG TIN trong z (probe tuyến tính, ridge CV 5 phần): z gốc vs z LoRA mã hoá được bao nhiêu (R²) các đặc trưng hình thái:
   log diện tích nhân, độ đậm nhân, độ đậm TƯƠNG ĐỐI (so với các nhân khác trong crop), số nhân hàng xóm, độ sáng vành quanh nhân.
3) Gallery: mỗi lớp 2 tế bào: crop | attention gốc | attention LoRA -> <OUT>/lora_attention/gallery.png
Chạy:  bash -c "source configs/riva_env.sh && python -u src/experiments/an_lora_attention.py --save ms_bg --fold 0"
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

_S = Path(__file__).resolve().parents[1]
for _p in (_S, _S / "stage0", _S / "stage1", _S / "stage2", _S / "stage3"):
    sys.path.insert(0, str(_p))
from config import WORK, OUT, CLASSES, SEED, load_annotations, load_image, load_mask, to_geom   # noqa: E402
from t34_e2e_lora import lora_backbone, reset_lora, AMP_DT   # noqa: E402
from t62_mslora import MSLoRA, parse_views, make_views   # noqa: E402

REG = ["nhân trung tâm", "vành quanh nhân", "nhân khác", "còn lại"]


def regions(lab, cx, cy, px):
    """Mask vùng trong crop px x px (toạ độ nguyên, đủ cho lưới 14 px): (4, px, px) bool."""
    H, W = lab.shape; x0, y0 = int(round(cx - px / 2)), int(round(cy - px / 2)); crop = np.zeros((px, px), lab.dtype)
    xs, ys = max(x0, 0), max(y0, 0); xe, ye = min(x0 + px, W), min(y0 + px, H)
    if xe > xs and ye > ys:
        crop[ys - y0:ye - y0, xs - x0:xe - x0] = lab[ys:ye, xs:xe]
    c = px // 2; L = crop[c, c]
    if L == 0:
        win = crop[c - 6:c + 7, c - 6:c + 7]; ids, cnt = np.unique(win[win > 0], return_counts=True); L = ids[cnt.argmax()] if len(ids) else 0
    C = crop == L if L else np.zeros_like(crop, bool)
    r = max(15, int(1.5 * np.sqrt(C.sum() / np.pi))) if C.any() else 15
    other = (crop > 0) & ~C
    ring = (ndi.binary_dilation(C, iterations=r) if C.any() else (np.hypot(*np.mgrid[-c:px - c, -c:px - c]) <= r)) & ~C & ~other
    rest = ~(C | ring | other)
    return np.stack([C, ring, other, rest]), crop, L


def patch_frac(R, grid, ps):
    """(4, px, px) -> (4, grid*grid) tỉ lệ diện tích vùng trong từng mảnh."""
    return R[:, :grid * ps, :grid * ps].reshape(len(R), grid, ps, grid, ps).mean((2, 4)).reshape(len(R), -1)


def main(a):
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import r2_score
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); rng = np.random.default_rng(SEED)
    ck = torch.load(WORK / a.save / f"fold{a.fold}.pt", map_location="cpu", weights_only=False); views = parse_views(ck["views"])
    assert len(views) == 1, "chỉ hỗ trợ 1 góc nhìn (v5: ctx:224:224)"; px, inp = views[0][1], views[0][2]
    bb = lora_backbone(a.backbone or ck["backbone"], dev, ck["rank"], ckpt=False)
    model = MSLoRA(bb, 1, ck["hier"], ck["obj"], ck.get("obj_mlp", False), ck.get("bg", False)).to(dev).eval()
    model.load_state_dict(ck["heads"], strict=False); scale_lora = model.scale.data.clone()
    npre = getattr(bb, "num_prefix_tokens", 1); ps = bb.patch_embed.patch_size[0]; grid = inp // ps
    blocks = list(bb.blocks)[-4:]; cap = {}
    hooks = [blk.attn.qkv.register_forward_hook(lambda m, i, o, k=k: cap.__setitem__(k, o.detach())) for k, blk in enumerate(blocks)]

    def cls_attn():
        maps = []
        for k, blk in enumerate(blocks):
            qkv = cap[k].float(); B, N, _ = qkv.shape; h = blk.attn.num_heads
            q, kk, _ = qkv.reshape(B, N, 3, h, -1).permute(2, 0, 3, 1, 4)
            q, kk = getattr(blk.attn, "q_norm", torch.nn.Identity())(q), getattr(blk.attn, "k_norm", torch.nn.Identity())(kk)
            att = ((q[:, :, :1] @ kk.transpose(-2, -1)) * q.shape[-1] ** -0.5).softmax(-1)[:, :, 0, npre:]   # CLS -> mảnh ảnh
            maps.append(att.mean(1))
        m = torch.stack(maps).mean(0); return (m / m.sum(1, keepdim=True)).cpu().numpy(), maps[-1].cpu().numpy()

    ann = load_annotations(); v = ann[ann.split == "val"].reset_index(drop=True); v["cls"] = v["class"].map(dict(enumerate(CLASSES)))
    pick = pd.concat([g.sample(min(len(g), a.per_class), random_state=SEED) for _, g in v.groupby("cls")]).reset_index(drop=True)
    xy = to_geom(pick[["x", "y"]].to_numpy()); rows, Z0, Z1, F_, gal = [], [], [], [], {}
    for f, ii in pick.groupby("image_filename").indices.items():
        img = load_image(f); lab = load_mask(f)
        if lab is None:
            continue
        x = make_views(img, xy[ii], views)[0].to(dev); out = {}
        for tag in ("goc", "lora"):
            if tag == "goc":
                reset_lora(bb, None); model.scale.data.zero_()
            else:
                reset_lora(bb, ck["lora"]); model.scale.data.copy_(scale_lora)
            with torch.no_grad(), torch.autocast(dev.type, dtype=AMP_DT, enabled=dev.type == "cuda" and AMP_DT != torch.float32):
                model([x]); out[tag] = (cls_attn(), model.last_z.float().cpu().numpy())
        gray = img.mean(-1)
        for n, i in enumerate(ii):
            R, crop, L = regions(lab, *xy[i], px); fr = patch_frac(R, grid, ps); area = fr.mean(1)
            g = gray[max(int(xy[i][1]) - px // 2, 0):int(xy[i][1]) + px // 2, max(int(xy[i][0]) - px // 2, 0):int(xy[i][0]) + px // 2]
            for tag in ("goc", "lora"):
                att = out[tag][0][0][n]; m = fr @ att
                rows.append(dict(cls=pick.cls[i], ban=tag, **{f"att_{r}": m[k] for k, r in enumerate(REG)}, **{f"dt_{r}": area[k] for k, r in enumerate(REG)},
                                 tap_trung=float(att[np.argsort(-att)[:16]].sum())))
            Rimg = R[:, :g.shape[0], :g.shape[1]] if g.shape == R.shape[1:] else None
            if Rimg is not None and R[0].any():
                dk = 255 - g[R[0]].mean(); od = [255 - g[crop[:g.shape[0], :g.shape[1]] == o].mean() for o in np.unique(crop[R[2]]) if o]
                F_.append([np.log(R[0].sum()), dk, dk - (np.median(od) if od else dk), len(od), g[R[1]].mean() if R[1].any() else np.nan])
                Z0.append(out["goc"][1][n]); Z1.append(out["lora"][1][n])
            if gal.get(pick.cls[i], 0) < 2:
                gal[pick.cls[i]] = gal.get(pick.cls[i], 0) + 1
                gal.setdefault("_items", []).append((pick.cls[i], x[n].float().cpu().numpy().transpose(1, 2, 0), out["goc"][0][0][n].reshape(grid, grid), out["lora"][0][0][n].reshape(grid, grid)))
    for h in hooks:
        h.remove()
    D = pd.DataFrame(rows); od_ = OUT / "lora_attention"; od_.mkdir(parents=True, exist_ok=True); D.to_csv(od_ / "attention_regions.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    M = D.groupby(["cls", "ban"]).mean(numeric_only=True)
    T = []
    for c in CLASSES:
        if (c, "goc") not in M.index:
            continue
        g0, g1 = M.loc[(c, "goc")], M.loc[(c, "lora")]; r = {"lớp": c, "n": int((D.cls == c).sum() / 2)}
        for reg in REG:
            r[f"{reg} %"] = f"{100 * g0[f'att_{reg}']:.0f} → {100 * g1[f'att_{reg}']:.0f}"
            r[f"{reg} ×DT"] = f"{g0[f'att_{reg}'] / max(g0[f'dt_{reg}'], 1e-6):.2f} → {g1[f'att_{reg}'] / max(g1[f'dt_{reg}'], 1e-6):.2f}"
        r["top16 mảnh %"] = f"{100 * g0['tap_trung']:.0f} → {100 * g1['tap_trung']:.0f}"; T.append(r)
    T = pd.DataFrame(T)
    print("== 1) ATTENTION CLS -> vùng (gốc → LoRA). '%' = phần attention; '×DT' = % attention / % diện tích (> 1: chú ý hơn mức diện tích)", flush=True)
    print(T[["lớp", "n"] + [f"{r} %" for r in REG] + ["top16 mảnh %"]].to_string(index=False), flush=True)
    print("\n" + T[["lớp"] + [f"{r} ×DT" for r in REG]].to_string(index=False), flush=True)
    if len(F_) > 30:
        Fm = np.asarray(F_, float); Z0, Z1 = np.asarray(Z0), np.asarray(Z1); names = ["log diện tích nhân", "độ đậm nhân", "độ đậm TƯƠNG ĐỐI", "số nhân hàng xóm", "độ sáng vành quanh nhân"]
        P = []
        for j, nm in enumerate(names):
            ok = np.isfinite(Fm[:, j]); r_ = {"đặc trưng": nm}
            for tag, Z in (("R² z gốc", Z0), ("R² z LoRA", Z1)):
                pr = cross_val_predict(RidgeCV(alphas=np.logspace(-1, 4, 12)), Z[ok], Fm[ok, j], cv=5); r_[tag] = r2_score(Fm[ok, j], pr)
            P.append(r_)
        P = pd.DataFrame(P); P["Δ"] = P["R² z LoRA"] - P["R² z gốc"]
        print(f"\n== 2) THÔNG TIN trong z (ridge CV 5 phần, {len(Fm)} tế bào): z mã hoá đặc trưng hình thái tốt hơn sau LoRA?\n" + P.round(3).to_string(index=False), flush=True)
        P.to_csv(od_ / "probe.csv", index=False, float_format="%.4f")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    it = gal.get("_items", []); fig, axs = plt.subplots(len(it), 3, figsize=(7.5, 2.5 * len(it)))
    for r_, (c, im, a0, a1) in enumerate(it):
        for k_, (title, A) in enumerate((("crop", None), ("UNI2-h gốc", a0), ("UNI2-h + LoRA", a1))):
            ax = axs[r_, k_]; ax.imshow(np.clip(im, 0, 1)); ax.axis("off")
            if A is not None:
                ax.imshow(np.kron(A / A.max(), np.ones((ps, ps))), cmap="inferno", alpha=0.55, extent=(0, grid * ps, grid * ps, 0))
            ax.set_title(f"{c} · {title}" if k_ == 0 else title, fontsize=9)
    fig.tight_layout(); fig.savefig(od_ / "gallery.png", dpi=110); print(f"-> {od_} (attention_regions.csv, probe.csv, gallery.png)\n=== DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--save", default="ms_bg"); ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--per_class", type=int, default=60); ap.add_argument("--backbone", default="", help="'tiny' để thử nhỏ trên CPU")
    main(ap.parse_args())
