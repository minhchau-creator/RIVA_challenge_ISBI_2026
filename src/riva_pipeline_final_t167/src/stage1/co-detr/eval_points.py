"""So detector bằng ĐIỂM TẾ BÀO không phân lớp trên VAL: AP không phân lớp (bộ chấm chính thức, mọi điểm cùng lớp 0, box 100, 100 điểm / ảnh)
+ recall@15 px (mọi lớp và từng lớp GT) + số điểm / ảnh. Đầu vào: <WORK>/raw_<tên>.csv (toạ độ HÌNH HỌC, cột score) từ codetr_points.py.
Chạy:  python -u src/stage1/co-detr/eval_points.py --names codetr top1
"""
import argparse
import sys
from pathlib import Path

# THƯ VIỆN
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stage3"))
from config import WORK, ANN_DIR, CLASSES, to_label   # noqa: E402
from t51_submit import official_map   # noqa: E402


# Đo detector nào tìm nhân tốt hơn (không xét lớp).
def main(a):
    gt = pd.read_csv(ANN_DIR / "val.csv"); imgs = set(gt.image_filename); rows = []
    g0 = gt[["image_filename", "x", "y", "width", "height"]].assign(**{"class": 0})
    # Với từng detector: đọc điểm, tính AP không phân lớp.
    for nm in a.names:
        f = WORK / f"raw_{nm}.csv"; fn = WORK / f"nodes_{nm}.csv"
        if f.exists():
            p = pd.read_csv(f)
        elif fn.exists():                                                  # không có raw: lấy điểm từ nodes_<tên>.csv (bỏ GT thêm vào)
            p = pd.read_csv(fn); p = p[p.get("source", "") != "gt_added"].rename(columns={"det_score": "score"}); print(f"[{nm}] dùng {fn.name}", flush=True)
        else:
            print(f"[{nm}] không có raw_{nm}.csv / nodes_{nm}.csv, bỏ qua", flush=True); continue
        p = p[p.image_filename.isin(imgs)].reset_index(drop=True)
        lab = to_label(p[["x", "y"]].to_numpy(float)); p["x"], p["y"] = lab[:, 0], lab[:, 1]
        top = p.sort_values("score", ascending=False).groupby("image_filename").head(100)
        pr = top[["image_filename", "x", "y"]].assign(width=100.0, height=100.0, conf=top.score.to_numpy(), **{"class": 0})
        m = official_map(pr, g0); r = {"detector": nm, "diem_anh": len(p) / max(p.image_filename.nunique(), 1), "AP_khong_lop": m["map"], "AP50": m["map_50"], "AP75": m["map_75"]}
        # Tính tỉ lệ nhãn có điểm cách <= 15 px.
        hit = np.zeros(len(gt), bool)
        for img, idx in gt.groupby("image_filename").indices.items():
            q = p[p.image_filename == img]
            if len(q):
                d, _ = cKDTree(q[["x", "y"]].to_numpy()).query(gt.iloc[idx][["x", "y"]].to_numpy()); hit[idx] = d <= 15
        r["rec15"] = hit.mean(); r.update({f"rec15_{c}": hit[gt["class"].to_numpy() == i].mean() for i, c in enumerate(CLASSES)})
        rows.append(r); print(f"[{nm}] AP không lớp {m['map']:.4f} | rec15 {hit.mean():.3f} | {r['diem_anh']:.0f} điểm / ảnh", flush=True)
    pd.set_option("display.width", 250); print("\n" + pd.DataFrame(rows).round(4).to_string(index=False), flush=True)


# Đọc tham số dòng lệnh.
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--names", nargs="+", default=["codetr", "top1"]); main(ap.parse_args())
