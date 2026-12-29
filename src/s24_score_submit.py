"""BLOCK 24 — Từ logits của s23: chấm val mọi GNN và ghi file nộp final cho ver1.
Hai cách ghi điểm: 'goc' = đúng thiết kế ver1 (mỗi nút 1 lớp, conf >= 0.05); 'top8' = 8 lớp mỗi nút (kỹ thuật có từ ver3, chỉ để so).
nilm_mult = 1 (đúng cách đo trong log s11_slidefolds). Không dò tham số trên val.
Chạy:  python src/s24_score_submit.py
Kết quả: results/s23_val_final/{val_pred_<gnn>_<kieu>.csv, bang_val.csv}, submission/ver1_<gnn>_<kieu>_final.csv
"""
import os
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]      # thư mục gốc repo
os.environ.setdefault("RIVA_WORK", str(HERE / "checkpoints")); os.environ.setdefault("RIVA_OUT", str(HERE / "results"))
import sys; sys.path.insert(0, str(HERE)); import riva_metrics; sys.modules["metrics"] = riva_metrics   # bộ chấm chính thức
import pandas as pd
from s12_postprocess import logits_to_predictions, to_submission
from s17_challenge_metric import official, load_gt

D = Path(os.environ.get("VER1_LOGITS", HERE / "results/s23_val_final")); SUB = Path(os.environ.get("VER1_SUB", HERE / "submission")); SUB.mkdir(exist_ok=True)
KIEU = {"goc": dict(topk=1, thr=.05), "top8": dict(topk=8, thr=.001)}
gt = load_gt("val"); bang = []
for g in ["stage1", "none", "gcn", "sage", "gatv2", "edgeconv"]:
    for k, kw in KIEU.items():
        p = to_submission(logits_to_predictions(pd.read_csv(D / f"logits_{g}_val.csv"), nilm_mult=1.0, **kw))
        p.to_csv(D / f"val_pred_{g}_{k}.csv", index=False); m = official(p, gt)
        bang.append(dict(gnn=g, kieu=k, mAP=m["map"], AP50=m["map_50"], AP75=m["map_75"], so_dong=len(p))); print(bang[-1], flush=True)
pd.DataFrame(bang).to_csv(D / "bang_val.csv", index=False)
for g in ["gatv2"]:
    for k, kw in KIEU.items():
        s = to_submission(logits_to_predictions(pd.read_csv(D / f"logits_{g}_final.csv"), nilm_mult=1.0, **kw))
        s.insert(0, "id", range(len(s))); f = SUB / f"ver1_{g}_{k}_final.csv"
        assert not f.exists(), f"{f} đã có, không ghi đè"
        s.to_csv(f, index=False); print(f, len(s), "dòng,", s.image_filename.nunique(), "ảnh")
print("=== DONE")
