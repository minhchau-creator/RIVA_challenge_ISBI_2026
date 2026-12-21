"""T171 — Suy luận TỪ ẢNH + đo thời gian cho hai bản, cùng ảnh, cùng GPU, từng ảnh một:
  t167 : bản tốt nhất (version 10, final 0.22294)  Co-DETR -> UNI2-h + LoRA (1 lần) -> CellposeSAM -> NuClick + Tier66 -> khối hiệu chỉnh -> hợp nhất
  v5   : bản RT-DETR (version 4, final 0.16221)    RT-DETR-X + P2 -> CellposeSAM -> U-Net hiệu chỉnh tâm (2 vòng × 8 hướng) -> UNI2-h + LoRA (5 fold) -> τ = 1
Không tính thời gian nạp model và ảnh khởi động. Mask CellposeSAM được chạy thật, không dùng mask có sẵn.
Ra: <RIVA3_OUT>/T171_T167/results_final.csv, <RIVA3_OUT>/T171_V5/results_final.csv (file nộp) và <RIVA3_OUT>/t171_infer_time/{t167,v5}.json, summary.csv.
Chạy bằng experiments/run_t171.sh.  Lệnh con: check | list | t167 | v5 | report"""
# THƯ VIỆN
import argparse
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_S = Path(__file__).resolve().parents[1]
for _p in (_S, _S / "stage1", _S / "stage1/rt-detr", _S / "stage2", _S / "stage3", _S / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from config import WORK, OUT, REFINE_MAX_SHIFT, FUSE_PX, S, images_of, image_path, load_image   # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
COLS = ["image_filename", "x", "y", "width", "height", "conf", "class"]
RTD_PT = WORK / "det_runs/rtdetr_x_nbs16/weights/best.pt"
REF_PT = WORK / "refiner/best.pt"
MAP = {"t167": 0.22294, "v5": 0.16221}


# Thư mục kết quả.
def outdir(a):
    d = OUT / ("t171_infer_time" + ("_smoke" if a.limit else "")); d.mkdir(parents=True, exist_ok=True); return d


# Danh sách ảnh cần chạy.
def names_of(a):
    v = set(images_of("val")); n = [x for x in images_of("final") if x not in v]
    return n[:a.limit] if a.limit else n


# Đường dẫn các mô hình fold của v5.
def v5_folds():
    for d in ("ms_bg", "ms_bgT1"):
        p = [WORK / d / f"fold{f}.pt" for f in range(5)]
        if all(x.exists() for x in p):
            return p
    return None


# ============ đo giờ ============
# Đồng hồ đo thời gian từng công đoạn.
class Clock:
    """sec[bước][ảnh] = giây (đồng bộ GPU trước và sau)."""

    def __init__(self):
        self.sec, self.busy, self.img = {}, 0, None

    def run(self, step, fn, *a, **k):
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter(); r = fn(*a, **k)
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        d = self.sec.setdefault(step, {}); d[self.img] = d.get(self.img, 0.0) + time.perf_counter() - t
        return r

    def wrap(self, step, fn):
        return lambda *a, **k: self.run(step, fn, *a, **k)


# Kiểm tra GPU có ai đang dùng không.
def others_busy():
    """True nếu tiến trình GPU của người khác đang tính toán (sm > 5 %)."""
    import os
    try:
        t = subprocess.run(["nvidia-smi", "pmon", "-c", "1", "-s", "u"], capture_output=True, text=True, timeout=15).stdout
    except Exception:
        return False
    for l in t.splitlines():
        f = l.split()
        if len(f) > 3 and f[1].isdigit() and int(f[1]) != os.getpid() and f[3].isdigit() and int(f[3]) > 5:
            return True
    return False


# Chờ đến khi GPU đủ bộ nhớ trống.
def wait_gpu(need_mb, minutes=30):
    """Đợi GPU rảnh: đủ bộ nhớ và không ai đang tính."""
    if DEV.type != "cuda":
        return
    for i in range(minutes * 2):
        free, total = (v / 2 ** 20 for v in torch.cuda.mem_get_info())
        if free >= min(need_mb, 0.7 * total) and not others_busy():
            return
        print(f"[gpu] đang bận (trống {free:.0f} MB, cần {need_mb}) -> đợi 30 s ({i + 1}/{minutes * 2})", flush=True); time.sleep(30)
    print("[gpu] CẢNH BÁO: hết thời gian đợi, vẫn chạy; số đo có thể bị chậm do người khác dùng chung GPU", flush=True)


# Chạy lần lượt từng ảnh.
def each(names, ck, tag, fn):
    """Chạy fn(ảnh) cho mọi ảnh; ảnh đầu chạy thêm một lần trước (khởi động, không tính giờ)."""
    keep = ck.sec; ck.sec = {}; ck.img = names[0]; fn(names[0]); ck.sec = keep
    for k, n in enumerate(names):
        ck.img = n; fn(n)
        if k % 5 == 0:
            ck.busy += others_busy()
        if (k + 1) % 10 == 0 or k + 1 == len(names):
            print(f"[{tag}] {k + 1}/{len(names)} ảnh", flush=True)


# Giải phóng bộ nhớ.
def free(*_):
    import gc
    gc.collect()
    if DEV.type == "cuda":
        torch.cuda.empty_cache()


# Lưu kết quả và thời gian.
def save(a, name, ck, rows, names, **info):
    d = OUT / f"T171_{name.upper()}{'_SMOKE' if a.limit else ''}"; d.mkdir(parents=True, exist_ok=True)
    r = rows[COLS].reset_index(drop=True).copy(); r.insert(0, "id", np.arange(len(r))); r.to_csv(d / "results_final.csv", index=False)
    g = torch.cuda.get_device_name(0) if DEV.type == "cuda" else "CPU"
    pk = torch.cuda.max_memory_allocated() / 2 ** 20 if DEV.type == "cuda" else 0
    (outdir(a) / f"{name}.json").write_text(json.dumps(dict(sec=ck.sec, names=names, busy=ck.busy, gpu=g, peak_mb=pk, **info)))
    print(f"-> {d / 'results_final.csv'} ({r.image_filename.nunique()} ảnh, {len(r)} dòng)", flush=True)


# ============ bản tốt nhất ============
# Đo bản tốt nhất T167.
def run_t167(a):
    import t167_model as TM
    import nuclick_feats
    import tier66_kong
    from t161_e2e_model import NucleusMasks, compare
    names = names_of(a); raw = pd.read_csv(outdir(a) / "codetr_raw.csv"); ck = Clock(); nodes = {}
    miss = set(names) - set(raw.image_filename); assert not miss, f"codetr_raw.csv thiếu {len(miss)} ảnh"
    raws = dict(tuple(raw.groupby("image_filename"))); wait_gpu(6000)
    m = TM.CervixE2E(torch.load(a.bundle, map_location="cpu", weights_only=False), DEV, cache=False)
    print(f"[t167] {a.bundle} | w = {m.fusion.w.item():.2f} | {len(m.members)} thành viên | {len(names)} ảnh", flush=True)
    m.detector = lambda ns: pd.concat([raws[n] for n in ns], ignore_index=True)          # box Co-DETR vừa chạy ở bước trước
    cp = NucleusMasks(cache=False); cp.net = cellpose(); m.masks = ck.wrap("CellposeSAM", lambda n, img: cp_eval(cp.net, img))
    enc = m.encode

    def encode(imgs, nd, *x, **k):
        nodes[ck.img] = len(nd); return ck.run("UNI2-h + LoRA", enc, imgs, nd, *x, **k)
    m.encode = encode
    TM.nuclei_table = ck.wrap("Đặc trưng nhân (CPU)", TM.nuclei_table)
    tier66_kong.scalar_features = ck.wrap("Đặc trưng nhân (CPU)", tier66_kong.scalar_features)
    nuclick_feats.image_feats = ck.wrap("NuClick", nuclick_feats.image_feats)
    out = {}
    each(names, ck, "t167", lambda n: out.__setitem__(n, ck.run("_tong", m.predict, [n], False)[0]))
    tot = ck.sec.pop("_tong"); ck.sec["Khối hiệu chỉnh, hợp nhất, phần còn lại"] = {n: tot[n] - sum(s.get(n, 0) for s in ck.sec.values()) for n in names}
    cj = json.loads((outdir(a) / "codetr_time.json").read_text()); ck.sec = {"Co-DETR": {n: cj["sec"][n] for n in names}, **ck.sec}
    rows = pd.concat([out[n] for n in names], ignore_index=True)
    save(a, "t167", ck, rows, names, nodes=nodes, peak_det=cj["peak_mb"], note="")
    ref = OUT / "E2E_T167_FULL_w0.1/results_final.csv"
    if ref.exists() and not a.limit:
        compare(rows, ref)                                                               # đối chiếu với file đã nộp
    print("=== DONE t171 t167", flush=True)


# Nạp CellposeSAM.
def cellpose():
    from cellpose import models
    return models.CellposeModel(gpu=DEV.type == "cuda")


# Chạy CellposeSAM một ảnh.
def cp_eval(net, img):
    return np.asarray(net.eval(img, diameter=None, batch_size=8)[0]).astype(np.int32)


# ============ v5 (RT-DETR) ============
# Nạp RT-DETR.
def rtdetr_model():
    from ultralytics import RTDETR
    real = RTD_PT.exists(); m = RTDETR(str(RTD_PT if real else _S / "stage1/rt-detr/rtdetr-x-p2.yaml"))
    m.model.model[-1].num_queries = 600; return m, real


# Lấy điểm nhân từ RT-DETR.
def rtdetr_points(m, n):
    from t15_fuse import fuse_image
    r = m.predict(str(image_path(n)), imgsz=S, conf=0.001, max_det=500, device=0 if DEV.type == "cuda" else "cpu", verbose=False)[0]
    b = r.boxes.xyxy.cpu().double().numpy(); sc = r.boxes.conf.cpu().double().numpy()
    d = pd.DataFrame(dict(x=(b[:, 0] + b[:, 2]) / 2, y=(b[:, 1] + b[:, 3]) / 2, score=sc, model=0))
    return pd.DataFrame([t[:3] for t in fuse_image(d, 1, FUSE_PX)], columns=["x", "y", "det_score"])


# Chỉnh lại tâm điểm.
def refine(net, n, g, m, nuc, rng):
    """= t17_refine.py: 2 vòng, TTA 8 hướng."""
    from t17_refine import start_points, predict_offsets
    g = g.reset_index(drop=True); img = load_image(n); st, _ = start_points(g, m, nuc, rng); cur, peak = st.copy(), np.ones(len(g)); bm = (m > 0).astype(np.uint8)
    for _ in range(2):
        off, pk = predict_offsets(net, img, bm, cur, DEV, True, 256); cur = cur + off; peak = np.minimum(peak, pk)
    ok = (np.hypot(*(cur - st).T) <= REFINE_MAX_SHIFT) & (peak >= 0.05); fin = np.where(ok[:, None], cur, st)
    return pd.DataFrame(dict(image_filename=n, x=fin[:, 0], y=fin[:, 1], det_score=g.det_score.to_numpy()))


# Đo bản v5.
def run_v5(a):
    from t16_refiner import RefinerUNet
    from t161_e2e_model import UNI2Encoder, nuclei_table, avg_folds
    from t51_submit import adjust, class_prior, merge_groups, make_rows
    names = names_of(a); ck = Clock(); note = []; wait_gpu(6000)
    # 1. RT-DETR
    det, real = rtdetr_model(); pts = {}
    each(names, ck, "v5 1/4 RT-DETR", lambda n: pts.__setitem__(n, ck.run("RT-DETR", rtdetr_points, det, n)))
    real_pts = real and REF_PT.exists()
    if not real_pts:                                                                      # thiếu trọng số -> điểm thật lấy từ nodes.csv đã có
        note.append("RT-DETR / bộ hiệu chỉnh tâm chạy bằng trọng số ngẫu nhiên cùng kiến trúc (chỉ để đo giờ), điểm tế bào lấy từ nodes.csv")
        nd = pd.read_csv(WORK / "nodes.csv"); nd = nd[(nd.source == "det") & nd.image_filename.isin(names)]
        pts = {n: g[["x", "y", "det_score"]].reset_index(drop=True) for n, g in nd.groupby("image_filename")}
        miss = set(names) - set(pts); assert not miss, f"nodes.csv thiếu {len(miss)} ảnh final -> cần chép {RTD_PT} và {REF_PT}"
        print("[v5] CHÚ Ý: " + note[0], flush=True)
    del det; free(); pk = torch.cuda.max_memory_allocated() if DEV.type == "cuda" else 0
    # 2. CellposeSAM
    wait_gpu(4000); net = cellpose(); msk, nuc = {}, {}

    def f2(n):
        msk[n] = ck.run("CellposeSAM", lambda: cp_eval(net, load_image(n))); nuc[n] = ck.run("Đặc trưng nhân (CPU)", nuclei_table, n, msk[n])
    each(names, ck, "v5 2/4 CellposeSAM", f2); del net; free()
    # 3. hiệu chỉnh tâm
    wait_gpu(3000); ref = RefinerUNet(pretrained=False).to(DEV).eval(); rng = json.loads((WORK / "nuclei_area_range.json").read_text()); cells = {}
    if REF_PT.exists():
        ref.load_state_dict(torch.load(REF_PT, map_location="cpu", weights_only=False)["state"])

    def f3(n):
        cells[n] = ck.run("Hiệu chỉnh tâm (U-Net, 2 vòng × 8 hướng)", refine, ref, n, pts[n], msk[n], nuc[n], rng)
    each(names, ck, "v5 3/4 hiệu chỉnh tâm", f3); del ref; msk.clear(); free()
    if not real_pts:
        cells = {n: g.assign(image_filename=n) for n, g in pts.items()}
    cells = {n: g[g.det_score >= 0.01].reset_index(drop=True) for n, g in cells.items()}
    # 4. UNI2-h + LoRA, 5 fold (không tính thời gian đổi fold)
    wait_gpu(5000); cks = [torch.load(p, map_location="cpu", weights_only=False) for p in v5_folds()]
    enc = UNI2Encoder({k: cks[0].get(k) for k in ("views", "backbone", "rank", "hier", "obj", "obj_mlp", "bg", "nbr_mask", "nbr_dilate")},
                      [dict(lora=c["lora"], heads=c["heads"]) for c in cks], DEV)
    assert not enc.T62.NBRM[0], "v5 không dùng mask nhân lân cận"
    P, O = {n: [] for n in names}, {n: [] for n in names}
    for f in range(5):
        enc.set_fold(f); tmp = {}
        each(names, ck, f"v5 4/4 UNI2-h fold {f}", lambda n: tmp.__setitem__(n, ck.run("UNI2-h + LoRA", lambda: enc(load_image(n), cells[n][["x", "y"]].to_numpy()))))
        for n in names:
            P[n].append(tmp[n][0]); O[n].append(tmp[n][1])
    prior = class_prior(); out = {}

    def post(n):                                                                          # = t123 (TB fold) + t51 (τ 1, gộp 16, α 1.25, γ 1, top-8, dedup 8)
        L, pl = avg_folds(P[n], O[n]); e = np.exp(L - L.max(1, keepdims=True)); b = cells[n].assign(plab=pl)
        p = adjust(e / e.sum(1, keepdims=True), 1.0, prior=prior); keep, M = merge_groups(b, 16.0)
        return make_rows(b.iloc[keep].reset_index(drop=True), M @ p, 8, 1.25, 100, 1.0, 8)
    each(names, ck, "v5 hậu xử lý", lambda n: out.__setitem__(n, ck.run("Hậu xử lý (CPU)", post, n)))
    save(a, "v5", ck, pd.concat([out[n] for n in names], ignore_index=True), names, nodes={n: len(cells[n]) for n in names}, peak_det=pk / 2 ** 20, note="; ".join(note))
    print("=== DONE t171 v5", flush=True)


# ============ kiểm tra / báo cáo ============
# Kiểm tra đủ file.
def check(a):
    import importlib.util as iu
    fin = names_of(a); folds = v5_folds()
    need = {"bundle T167": Path(a.bundle), "nuclei_area_range.json": WORK / "nuclei_area_range.json", "morph_stats.json": WORK / "morph_stats.json"}
    ok = True
    for k, p in need.items():
        e = p.exists(); ok &= e; print(f"  {'OK   ' if e else 'THIẾU'} {k}: {p}")
    for m in ("ultralytics", "cellpose", "monai", "skimage", "timm"):
        e = iu.find_spec(m) is not None; ok &= e; print(f"  {'OK   ' if e else 'THIẾU'} gói python {m}")
    ok &= folds is not None; print(f"  {'OK   ' if folds else 'THIẾU'} v5 5 fold: {folds[0].parent if folds else WORK / 'ms_bg'}")
    for k, p in (("RT-DETR", RTD_PT), ("bộ hiệu chỉnh tâm", REF_PT)):
        print(f"  {'OK   ' if p.exists() else 'THIẾU (vẫn đo giờ được, nhưng file v5 không phải dự đoán đầu-cuối)'} {k}: {p}")
    if not (RTD_PT.exists() and REF_PT.exists()):
        nd = pd.read_csv(WORK / "nodes.csv", usecols=["image_filename", "source"]) if (WORK / "nodes.csv").exists() else pd.DataFrame(columns=["image_filename", "source"])
        c = len(set(fin) & set(nd.image_filename[nd.source == "det"])); ok &= c == len(fin); print(f"  nodes.csv có {c}/{len(fin)} ảnh final")
    print(f"  {len(fin)} ảnh final | {torch.cuda.get_device_name(0) if DEV.type == 'cuda' else 'KHÔNG có GPU'}")
    print("[check] " + ("đủ để chạy" if ok else "CÒN THIẾU, xem các dòng THIẾU ở trên"), flush=True)
    sys.exit(0 if ok else 1)


# In báo cáo thời gian.
def report(a):
    d = outdir(a); rows = []; print("\n================ THỜI GIAN SUY LUẬN (giây / ảnh 1024×1024, từng ảnh một) ================")
    for k, title in (("t167", "BẢN TỐT NHẤT T167 (Co-DETR + UNI2-h 1 lần)"), ("v5", "V5 (RT-DETR + UNI2-h TB 5 fold)")):
        if not (d / f"{k}.json").exists():
            print(f"{title}: chưa có {k}.json"); continue
        j = json.loads((d / f"{k}.json").read_text()); n = j["names"]
        T = pd.DataFrame({s: [v.get(x, 0.0) for x in n] for s, v in j["sec"].items()}, index=n); tot = T.sum(1)
        print(f"\n{title} | {j['gpu']} | {len(n)} ảnh | {np.mean([j['nodes'][x] for x in n]):.0f} nút / ảnh qua UNI2-h")
        for s in T:
            print(f"  {s:<44s} {T[s].mean():7.3f} ± {T[s].std(ddof=0):.3f}   {100 * T[s].mean() / tot.mean():5.1f} %"); rows.append(dict(model=k, buoc=s, tb=T[s].mean(), sd=T[s].std(ddof=0)))
        print(f"  {'TỔNG':<44s} {tot.mean():7.3f} ± {tot.std(ddof=0):.3f}   (trung vị {tot.median():.3f}; {60 / tot.mean():.1f} ảnh / phút)")
        rows.append(dict(model=k, buoc="TONG", tb=tot.mean(), sd=tot.std(ddof=0)))
        if k == "v5":
            t1 = tot - T["UNI2-h + LoRA"] * 0.8
            print(f"  {'(nếu chỉ dùng 1 fold thay vì 5)':<44s} {t1.mean():7.3f} ± {t1.std(ddof=0):.3f}   <- suy ra từ số đo, không phải cấu hình đã nộp"); rows.append(dict(model=k, buoc="TONG_1fold", tb=t1.mean(), sd=t1.std(ddof=0)))
        print(f"  bộ nhớ GPU đỉnh {max(j['peak_mb'], j['peak_det']) / 1024:.1f} GB | mAP final đã nộp {MAP[k]:.5f}".replace(".", ","))
        if j["busy"]:
            print(f"  CẢNH BÁO: {j['busy']} lần kiểm tra thấy người khác đang tính trên GPU -> nên đo lại khi GPU rảnh")
        if j["note"]:
            print("  Ghi chú: " + j["note"])
    pd.DataFrame(rows).to_csv(d / "summary.csv", index=False); print(f"\n-> {d / 'summary.csv'}\n=== DONE t171 report", flush=True)


# Chọn lệnh con.
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["check", "list", "t167", "v5", "report"])
    ap.add_argument("--limit", type=int, default=0, help="chạy thử N ảnh đầu"); ap.add_argument("--bundle", default=str(WORK / "t167_cervix_e2e_w01.pt")); a = ap.parse_args()
    if a.cmd == "list":
        (outdir(a) / "imgs.txt").write_text("".join(f"{n}\t{image_path(n)}\n" for n in names_of(a))); wait_gpu(7000)
    else:
        {"check": check, "t167": run_t167, "v5": run_v5, "report": report}[a.cmd](a)
