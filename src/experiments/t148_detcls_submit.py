"""T148 · File nộp "lớp của detector top1 trên nút của pipeline" dựng ĐÚNG (theo chẩn đoán T147, val):
  A detector nộp thẳng .2440 | S1 cũ (Q chuẩn hoá · det^1.25 · p_tb) .2277 | D (Q THÔ + gộp 16 + dedup 8) .2442 = không mất gì.
Biến thể (cùng nút, cùng gộp 16 px theo det gốc, dedup 8, top-8 lớp, box 100):
  D       conf lớp c = điểm thô của detector cho lớp c (max trong FUSE_PX)
  D_obj_g conf lớp c = Q_c · s^g, s = objectness T134 (pred_<V6>_obj.csv, det := s); g quét trên val
Ghi <RIVA3_OUT>/t148_<tên>/results_final.csv (+ results_val.csv) cho D và cho g tốt nhất trên val (+ g = 0.5 cố định để đối chứng).
Chạy:  python -u src/experiments/t148_detcls_submit.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage3"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import WORK, OUT, ANN_DIR, images_of   # noqa: E402
from t51_submit import official_map, load_probs, make_rows, merge_groups   # noqa: E402
from t147_s1_diag import q_raw, V6   # noqa: E402


def build(base, Q, keep, M, det):
    b = base.iloc[keep].reset_index(drop=True).assign(det_score=det[keep]); return make_rows(b, M @ Q, 8, 1.0, 100, 0.0, 8)


def main():
    raw = pd.read_csv(WORK / "raw_top1cls.csv")
    base, _ = load_probs([V6]); obj, _ = load_probs([V6 + "_obj"])
    assert (obj.node_id.to_numpy() == base.node_id.to_numpy()).all(), "pred _obj phải cùng thứ tự nút"
    Q = q_raw(base, raw); s = np.clip(obj.det_score.to_numpy(), 1e-6, 1)
    gt = pd.read_csv(ANN_DIR / "val.csv")[["image_filename", "x", "y", "width", "height", "class"]]
    parts = {}
    for sp in ("val", "test"):
        k = (base.split == sp).to_numpy(); b = base[k].reset_index(drop=True); keep, M = merge_groups(b, 16)
        parts[sp] = (b, Q[k], keep, M, s[k])
    gtv = gt[gt.image_filename.isin(set(parts["val"][0].image_filename))]
    mp = lambda df: official_map(df[["image_filename", "x", "y", "width", "height", "conf", "class"]], gtv)["map"]

    def rows(sp, g):
        b, q, keep, M, sv = parts[sp]; return build(b, q, keep, M, np.ones(len(b)) if g is None else sv ** g)
    res = {"D": mp(rows("val", None))}
    for g in (0.25, 0.5, 0.75, 1.0, 1.5):
        res[f"D_obj_g{g}"] = mp(rows("val", g))
    for k, v in res.items():
        print(f"   val {k:12s}: {v:.4f}", flush=True)
    best = max((k for k in res if k != "D"), key=res.get)
    names = set(images_of("final"))
    for tag in dict.fromkeys(["D", best, "D_obj_g0.5"]):
        g = None if tag == "D" else float(tag.split("_g")[1]); d = OUT / f"t148_{tag}"; d.mkdir(parents=True, exist_ok=True)
        rows("val", g).to_csv(d / "results_val.csv", index=False)
        sub = rows("test", g); sub = sub[sub.image_filename.isin(names)].reset_index(drop=True); sub.insert(0, "id", np.arange(len(sub)))
        sub.to_csv(d / "results_final.csv", index=False)
        print(f"-> {d / 'results_final.csv'}  ({sub.image_filename.nunique()} ảnh, {len(sub)} dòng, val {res[tag]:.4f})", flush=True)
    print("=== DONE t148", flush=True)


if __name__ == "__main__":
    main()
