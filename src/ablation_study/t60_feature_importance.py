"""ABLATION · tầm quan trọng của từng NHÓM đặc trưng cho phân loại (3 tầng bằng chứng).
stage3  Shapley CHÍNH XÁC theo nhóm cho FusionNet tầng 3. 4 nhóm đầu vào: nhân (crop 64, Q) / tế bào (crop 128) / ngữ cảnh (crop 256) /
        xám + FFT (ResNet-18) -> 2^4 = 16 tổ hợp. Dùng 5 model fold đã train (stage3/fold{f}.pt), đánh giá OUT-OF-FOLD trên token cache
        (t21; với tokens_ext chỉ đánh giá tế bào RIVA, dữ liệu ngoài có fold 99), biến thể 0, tế bào có nhãn. Hình thái và CLS KHÔNG đi vào tầng 3 (chỉ vào vector nút tầng 4) -> xem stage4.
stage4  như trên cho model tầng 4 (model_<tên>.pt của t42) trên val. Nhóm: CLS UNI2-h / hình thái / tầng 3 (xác suất + thứ bậc + p(có nhãn)
        + logit nền của phần dư) / det_score / LoRA (nếu model dùng) / ngữ cảnh đồ thị (bỏ = mỗi nút chỉ nhìn chính nó, như ctx_drop khi train).
        Chỉ biến thể 0 (không TTA).
        "Bỏ" một nhóm = thay đầu vào nhóm đó của mỗi tế bào bằng đầu vào của một tế bào NGẪU NHIÊN khác (hoán vị: giữ phân bố biên,
        không đưa vector 0 nằm ngoài phân bố lúc train); trung bình --repeats lần hoán vị (cùng hoán vị cho mọi tổ hợp).
        v(S) = macro-F1 8 nhãn / acc / F1 từng lớp khi chỉ giữ thật các nhóm trong S;  φ_i = Σ_S |S|!(n-|S|-1)!/n! · [v(S ∪ {i}) - v(S)],
        Σ_i φ_i = v(tất cả) - v(∅). Kèm "bỏ riêng" = v(tất cả) - v(tất cả \\ {i}) và "chỉ mình" = v({i}) - v(∅).
probe   linear probe từng nhóm = lượng thông tin nhóm TỰ CHỨA (không phụ thuộc FusionNet): logistic regression (chuẩn hoá, class_weight
        balanced) trên token cache, OOF 5 fold theo slide + train toàn bộ -> val. Nhóm: nhân / tế bào / ngữ cảnh (trung bình token hợp lệ),
        CLS, hình thái, xám + FFT (ResNet-18 ImageNet ĐÓNG BĂNG, conv1 2 kênh như FusionNet lúc khởi tạo -> đánh giá thấp nhánh này vì
        trong FusionNet nó được train), tất cả (nối).
Bằng chứng thứ 3 (train lại, bỏ hẳn một nguồn): t32_stage3.py --drop ... (README.md).

Chạy:  python src/ablation_study/t60_feature_importance.py stage3 [--repeats 3]
       python src/ablation_study/t60_feature_importance.py stage4 --model_name C_s0
       python src/ablation_study/t60_feature_importance.py probe
Kết quả: <RIVA3_OUT>/t60_importance/{stage3|stage4_<tên>}_{coalitions,shapley}.csv, probe.csv (+ probe_feats.npz)
"""
import argparse
import itertools
import sys
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # module của pipeline 3
from config import OUT, S, SEED, CLASSES, BG_ID, N_FOLDS

N_CLS = len(CLASSES)
RES = OUT / "t60_importance"
METRICS = ["macro_f1", "acc"] + [f"F1_{c}" for c in CLASSES]


def metrics(y, pred):
    f1 = f1_score(y, pred, labels=range(N_CLS), average=None, zero_division=0)
    present = np.isin(np.arange(N_CLS), y)
    return np.concatenate([[f1[present].mean(), np.mean(y == pred)], np.where(present, f1, np.nan)])


def coalitions(names):
    return [frozenset(c) for k in range(len(names) + 1) for c in itertools.combinations(names, k)]


def shapley_table(names, v):
    """v: {frozenset: vector chỉ số}. Trả bảng φ (mỗi chỉ số) + bỏ riêng / chỉ mình trên macro-F1."""
    n, full, empty = len(names), frozenset(names), frozenset()
    rows = []
    for i in names:
        others = [j for j in names if j != i]
        phi = sum(factorial(k) * factorial(n - k - 1) / factorial(n) * (v[frozenset(s) | {i}] - v[frozenset(s)])
                  for k in range(n) for s in itertools.combinations(others, k))
        r = dict(nhóm=i, **{f"phi_{m}": x for m, x in zip(METRICS, phi)})
        r["bỏ_riêng_macro_f1"] = v[full][0] - v[full - {i}][0]
        r["chỉ_mình_macro_f1"] = v[frozenset({i})][0] - v[empty][0]
        rows.append(r)
    t = pd.DataFrame(rows).sort_values("phi_macro_f1", ascending=False)
    print(f"v(tất cả) macro-F1 {v[full][0]:.4f} | v(∅) {v[empty][0]:.4f} | Σφ = {t.phi_macro_f1.sum():.4f}")
    return t


def save(tag, names, v):
    RES.mkdir(parents=True, exist_ok=True)
    co = pd.DataFrame([dict(giữ=" + ".join(sorted(s)) or "(không)", n_nhóm=len(s), **dict(zip(METRICS, v[s]))) for s in coalitions(names)])
    co.to_csv(RES / f"{tag}_coalitions.csv", index=False, float_format="%.4f")
    t = shapley_table(names, v)
    t.to_csv(RES / f"{tag}_shapley.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(t[["nhóm", "phi_macro_f1", "bỏ_riêng_macro_f1", "chỉ_mình_macro_f1"] + [f"phi_F1_{c}" for c in CLASSES]].round(4).to_string(index=False))
    print("->", RES / f"{tag}_shapley.csv")


# ---------------- tầng 3 ----------------
GROUPS3 = {"nhân": ("tok_n", "val_n"), "tế bào": ("tok_c", "val_c"), "ngữ cảnh": ("tok_x", "val_x"), "xám+FFT": ("crop128",)}


@torch.no_grad()
def fusion_pred(net, full, ix, dev, bs):
    from t32_stage3 import KEYS
    n, out = len(ix["crop128"]), []
    for i in range(0, n, bs):
        inp = []
        for k in KEYS:
            t = full[k][torch.as_tensor(ix[k][i:i + bs])].to(dev, non_blocking=True)
            inp.append(t.float() if t.dtype == torch.float16 else t)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            _, lg, _ = net(*inp)
        out.append(lg.float()[:, :N_CLS].argmax(1).cpu().numpy())               # bỏ cột 'không nhãn' (như labeled_f1 của t32)
    return np.concatenate(out)


def run_stage3(a, dev):
    from t32_stage3 import open_cache, KEYS
    from t33_node_feats import load_fold_models
    arr, idx, _ = open_cache()
    models = load_fold_models(dev)
    names, co = list(GROUPS3), coalitions(list(GROUPS3))
    preds = {(s, r): [] for s in co for r in range(a.repeats)}; ys = []
    for f, net in sorted(models.items()):
        if net.drop_src:
            raise SystemExit(f"fold {f} là model đã bỏ nguồn {net.drop_src}: Shapley cần model đầy đủ (RIVA3_ST3 = stage3)")
        rows = np.sort(idx[(idx.fold == f) & (idx.variant == 0) & (idx.label < BG_ID)].row.to_numpy())
        if len(rows) == 0:
            continue
        full = {k: torch.from_numpy(np.ascontiguousarray(arr[k][rows])) for k in KEYS}
        ys.append(idx.label.to_numpy()[rows])                                     # idx.row == vị trí hàng
        rng = np.random.default_rng(SEED + f)
        perm = [{g: rng.permutation(len(rows)) for g in names} for _ in range(a.repeats)]
        ident = np.arange(len(rows))
        for s in co:
            for r in range(a.repeats):
                if r and len(s) == len(names):                                   # không hoán vị gì -> mọi lần lặp như nhau
                    preds[(s, r)].append(preds[(s, 0)][-1]); continue
                ix = {k: (ident if g in s else perm[r][g]) for g, ks in GROUPS3.items() for k in ks}
                preds[(s, r)].append(fusion_pred(net, full, ix, dev, a.bs))
        print(f"fold {f}: {len(rows)} tế bào có nhãn, {len(co)} tổ hợp x {a.repeats} lần hoán vị")
        del full
    y = np.concatenate(ys)
    v = {s: np.nanmean([metrics(y, np.concatenate(preds[(s, r)])) for r in range(a.repeats)], 0) for s in co}
    print(f"== tầng 3 (FusionNet), OOF {len(y)} tế bào có nhãn ==")
    save("stage3", names, v)


# ---------------- tầng 4 ----------------
def run_stage4(a, dev):
    from graph_data import load_graphs, node_input, nilm_bias, PRED_DIR
    from t42_graph import GraphTransformer, GraphPool
    from geom import dihedral_xy
    ck = torch.load(PRED_DIR / f"model_{a.model_name}.pt", map_location="cpu", weights_only=False)
    arg = ck["args"]; use_cls, use_lora = not arg.get("no_cls"), not arg.get("no_lora_feat")
    net = (GraphTransformer(ck["f_in"], arg.get("d", 256), arg.get("heads", 4), arg.get("layers", 2)) if arg.get("model", "C") == "C"
           else GraphPool(ck["f_in"], arg.get("d", 256)))
    net.load_state_dict(ck["state"]); net = net.to(dev).eval()
    val = load_graphs({"val"})
    g0 = val[0]

    def layout(has_plab):                                                    # thứ tự cột như node_input: [CLS] hình thái p ord det [plab] [LoRA]
        dims = ([("CLS UNI2-h", g0["cls"].shape[-1])] if use_cls else []) + [("hình thái", g0["morph"].shape[1]), ("tầng 3", N_CLS + 1),
                                                                              ("det_score", 1)] + ([("tầng 3", 1)] if has_plab else [])
        if use_lora and g0.get("plora") is not None:
            dims.append(("LoRA", N_CLS))
        cols, o = {}, 0
        for nm, d in dims:
            cols.setdefault(nm, []).extend(range(o, o + d)); o += d
        return cols, o
    cols, o = layout(True)
    has_plab = o == ck["f_in"]
    if not has_plab:                                                         # model của t42 bản cũ: vector nút chưa có p(có nhãn)
        cols, o = layout(False)
    assert o == ck["f_in"], f"số chiều vector nút {o} khác model {ck['f_in']} (RIVA3_NF có đúng thư mục model đã dùng?)"
    names = list(cols) + ["ngữ cảnh đồ thị"]
    H = np.concatenate([node_input(g, 0, use_cls, use_lora) for g in val]).astype(np.float32)
    if not has_plab:
        H = np.delete(H, (g0["cls"].shape[-1] if use_cls else 0) + g0["morph"].shape[1] + N_CLS + 2, 1)
        print("model bản cũ: bỏ cột p(có nhãn) khỏi vector nút")
    L0 = np.concatenate([g["logit"][:, 0] for g in val]); W = np.concatenate([g["det"] for g in val])
    y = np.concatenate([g["y"] for g in val]); lab = y >= 0
    cut = np.cumsum([0] + [len(g["y"]) for g in val])
    xy = [torch.as_tensor(dihedral_xy(g["xy"], int(g["variants"][0]), S), dtype=torch.float32, device=dev) for g in val]
    rng = np.random.default_rng(SEED)
    perm = [{nm: rng.permutation(len(H)) for nm in cols} for _ in range(a.repeats)]
    co, v = coalitions(names), {}
    with torch.no_grad():
        for s in co:
            res = []
            for r in range(a.repeats if len(s) < len(names) else 1):
                h, l0, w = H.copy(), L0, W
                for nm, cs in cols.items():
                    if nm not in s:
                        h[:, cs] = H[perm[r][nm]][:, cs]
                        if nm == "tầng 3":
                            l0 = L0[perm[r][nm]]                           # logit nền của phần dư cũng là đầu ra tầng 3
                        if nm == "det_score":
                            w = W[perm[r][nm]]                             # trọng số ngữ cảnh của GraphPool
                pred = []
                for i, g in enumerate(val):
                    sl = slice(cut[i], cut[i + 1])
                    delta = net(torch.as_tensor(h[sl], device=dev), xy[i], torch.as_tensor(w[sl], device=dev),
                                no_ctx="ngữ cảnh đồ thị" not in s)
                    L = torch.as_tensor(l0[sl], device=dev) + arg.get("c", 2.0) * torch.tanh(delta[:, :N_CLS])
                    pred.append(nilm_bias(torch.log_softmax(L, 1).cpu().numpy()).argmax(1))
                res.append(metrics(y[lab], np.concatenate(pred)[lab]))
            v[s] = np.nanmean(res, 0)
    print(f"== tầng 4 ({a.model_name}), val {int(lab.sum())} tế bào có nhãn, {len(co)} tổ hợp ==")
    save(f"stage4_{a.model_name}", names, v)


# ---------------- linear probe ----------------
def probe_features(a, dev):
    import torchvision
    from t32_stage3 import open_cache, TOK
    from features import gray_fft
    p = RES / "probe_feats.npz"
    if p.exists() and not a.overwrite:
        z = np.load(p, allow_pickle=True)
        print("dùng lại", p, "(--overwrite để tính lại)")
        return {k: z[k] for k in z.files if k not in ("label", "fold")}, z["label"], z["fold"]
    arr, idx, _ = open_cache()
    sel = idx[(idx.variant == 0) & (idx.label < BG_ID) & idx.fold.between(-1, N_FOLDS - 1)].sort_values("row")   # bỏ dữ liệu ngoài (fold 99)
    rows = sel.row.to_numpy()
    r18 = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    c1 = torch.nn.Conv2d(2, 64, 7, 2, 3, bias=False)
    with torch.no_grad():
        c1.weight.copy_(r18.conv1.weight.mean(1, keepdim=True).repeat(1, 2, 1, 1))
    cnn = torch.nn.Sequential(c1, r18.bn1, r18.relu, r18.maxpool, r18.layer1, r18.layer2, r18.layer3, r18.layer4,
                              torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten()).to(dev).eval()
    morph = np.load(TOK / "morph.npy", mmap_mode="r") if (TOK / "morph.npy").exists() else None
    feats = {k: [] for k in ("nhân", "tế bào", "ngữ cảnh", "CLS UNI2-h", "xám+FFT") + (("hình thái",) if morph is not None else ())}
    cls = np.load(TOK / "cls.npy", mmap_mode="r")
    pool = lambda t, m: (t.astype(np.float32) * m[..., None]).sum(1) / np.maximum(m.sum(1, keepdims=True), 1)
    for i in range(0, len(rows), a.bs):
        r = rows[i:i + a.bs]
        for nm, kt, kv in (("nhân", "tok_n", "val_n"), ("tế bào", "tok_c", "val_c"), ("ngữ cảnh", "tok_x", "val_x")):
            feats[nm].append(pool(np.asarray(arr[kt][r]), np.asarray(arr[kv][r])))
        feats["CLS UNI2-h"].append(np.asarray(cls[r], np.float32))
        if morph is not None:
            feats["hình thái"].append(np.asarray(morph[r], np.float32))
        with torch.no_grad():
            feats["xám+FFT"].append(cnn(gray_fft(torch.from_numpy(np.asarray(arr["crop128"][r])).to(dev))).float().cpu().numpy())
        print(f"\r  đặc trưng probe {min(i + a.bs, len(rows))}/{len(rows)}", end="")
    print()
    feats = {k: np.concatenate(v) for k, v in feats.items()}
    RES.mkdir(parents=True, exist_ok=True)
    np.savez(p, label=sel.label.to_numpy(), fold=sel.fold.to_numpy(), **feats)
    return feats, sel.label.to_numpy(), sel.fold.to_numpy()


def run_probe(a, dev):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    feats, y, fold = probe_features(a, dev)
    feats["tất cả"] = np.concatenate(list(feats.values()), 1)
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=a.C, max_iter=a.max_iter, class_weight="balanced"))
    rows = []
    for nm, X in feats.items():
        tr = fold >= 0
        oof = np.full(len(y), -1)
        for f in range(N_FOLDS):
            te = fold == f
            if te.any():
                oof[te] = mk().fit(X[tr & ~te], y[tr & ~te]).predict(X[te])
        m_oof = metrics(y[tr], oof[tr])
        ho = fold == -1
        m_val = metrics(y[ho], mk().fit(X[tr], y[tr]).predict(X[ho])) if ho.any() else np.full(len(METRICS), np.nan)
        rows.append(dict(nhóm=nm, số_chiều=X.shape[1], oof_macro_f1=m_oof[0], oof_acc=m_oof[1], val_macro_f1=m_val[0],
                         **{f"oof_F1_{c}": x for c, x in zip(CLASSES, m_oof[2:])}))
        print(f"  {nm:12s} {X.shape[1]:5d} chiều | OOF macro-F1 {m_oof[0]:.4f} | val macro-F1 {m_val[0]:.4f}")
    t = pd.DataFrame(rows)
    t.to_csv(RES / "probe.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(t.round(3).to_string(index=False))
    print("->", RES / "probe.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["stage3", "stage4", "probe"])
    ap.add_argument("--repeats", type=int, default=3, help="số lần hoán vị (Shapley)")
    ap.add_argument("--model_name", default="C_s0", help="stage4: model_<tên>.pt của t42")
    ap.add_argument("--bs", type=int, default=512); ap.add_argument("--device", default="cuda")
    ap.add_argument("--C", type=float, default=0.1, help="probe: nghịch đảo độ mạnh regularization")
    ap.add_argument("--max_iter", type=int, default=2000); ap.add_argument("--overwrite", action="store_true", help="probe: tính lại đặc trưng")
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    dict(stage3=run_stage3, stage4=run_stage4, probe=run_probe)[a.mode](a, dev)
