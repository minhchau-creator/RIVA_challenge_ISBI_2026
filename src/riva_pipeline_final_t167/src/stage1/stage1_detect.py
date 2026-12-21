"""STAGE 1 · PHÁT HIỆN TẾ BÀO (tâm + điểm det, chưa phân lớp) — một file chạy hết, mỗi bước là một hàm gọi script gốc với tham số cố định.

Bản tốt nhất (final 0.18623) dùng HAI detector cho hai việc khác nhau:
  1A · RT-DETR-X + P2 tự train trên RIVA train -> nodes.csv cho ẢNH TRAIN.
       Dùng để HỌC stage 2: mẫu nền / mẫu dương mềm của v5 và nút train (OOF) của head cây v6.
  1B · Center-DETR (Co-DINO Swin-L, trọng số Track A của đội Yan Kong) -> nodes_codetr.csv cho ẢNH VAL / TEST / FINAL.
       Dùng để DỰ ĐOÁN. Chỉ lấy VỊ TRÍ + điểm det; bỏ xác suất lớp của Co-DINO. Chạy trong env conda riêng (torch 1.11 + mmcv 1.6.1).
Mỗi bước tự bỏ qua nếu đã có kết quả (chạy lại được sau khi ngắt).

Chạy (từ gốc repo, sau khi đã có src/riva_env.sh):  bash src/stage1/stage1_detect.sh [--part A|B|AB] [--no_refine]
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent                   # src/stage1
RTD = HERE / "rt-detr"                                   # code chạy RT-DETR (1A)
CTD = HERE / "co-detr"                                   # code chạy Center-DETR / Co-DETR (1B)
sys.path.insert(0, str(HERE.parent))                     # src (config.py)
from config import WORK, images_of, image_path   # noqa: E402

PY = sys.executable
_src = HERE.parent                                        # script con import được config (src) và module stage khác
os.environ["PYTHONPATH"] = os.pathsep.join([str(_src)] + [str(_src / f"stage{i}") for i in range(4)] + [str(RTD), str(CTD)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))


# Chạy một lệnh con và in lệnh đó ra màn hình.
def run(*cmd, cwd=None):
    print("   $", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=cwd)


# Kiểm tra bước đã có kết quả chưa, có rồi thì bỏ qua.
def step(name, done_file):
    """In tên bước; trả False (bỏ qua) nếu file kết quả đã có."""
    done = (WORK / done_file).exists()
    print(f"\n=== {name}" + ("  [đã có -> bỏ qua]" if done else ""), flush=True)
    return not done


# ---------------- 1A · RT-DETR (ảnh TRAIN) ----------------
# PHẦN 1A. Ảnh TRAIN: train RT-DETR, gộp điểm, hiệu chỉnh tâm, ghép nhãn.
def stage_1a(a):
    det = a.det
    if step("1A.1 dữ liệu cho detector (box 1 lớp quanh mỗi điểm GT)", "det_yolo/data.yaml"):
        run(PY, RTD / "t12_det_data.py")
    if step("1A.2 khởi tạo RT-DETR-X + P2 từ trọng số COCO", "det_runs/rtdetr_x_p2_init.pt"):
        run(PY, RTD / "t13_rtdetr.py", "init")
    if step(f"1A.3 train RT-DETR ({det}) trên RIVA train", f"det_runs/{det}/weights/best.pt"):
        run(PY, "-u", RTD / "t13_rtdetr.py", "train", "--name", det, "--epochs", 150, "--batch", 8, "--patience", 40, "--nbs", 16)
    if step("1A.4 dự đoán mọi ảnh (600 query, tối đa 500 điểm / ảnh)", f"raw_{det}.csv"):
        run(PY, "-u", RTD / "t13_rtdetr.py", "predict", "--name", det, "--splits", "train", "val", "test", "final", "--num_queries", 600, "--max_det", 500)
    if step("1A.5 gộp điểm trùng (<= 12 px)", "fused.csv"):
        run(PY, RTD / "t15_fuse.py", "--raw", det)
    if a.no_refine:
        if step("1A.6 (bỏ hiệu chỉnh tâm) fused.csv -> cells.csv", "cells.csv"):
            import pandas as pd
            pd.read_csv(WORK / "fused.csv").to_csv(WORK / "cells.csv", index=False)
    else:
        if step("1A.6a train bộ hiệu chỉnh tâm (U-Net)", "refiner/best.pt"):
            run(PY, "-u", RTD / "t16_refiner.py", "--cells", "fused.csv")
        if step("1A.6b hiệu chỉnh tâm -> cells.csv", "cells.csv"):
            run(PY, "-u", RTD / "t17_refine.py", "--cells", "fused.csv", "--out", "cells.csv")
    if step("1A.7 nút + nhãn ghép GT -> nodes.csv", "nodes.csv"):
        run(PY, HERE / "t18_match_nodes.py", "--cells", "cells.csv", "--out", "nodes.csv")


# ---------------- 1B · Center-DETR (ảnh VAL / TEST / FINAL) ----------------
# PHẦN 1B. Ảnh VAL / TEST / FINAL: chạy Co-DETR, đổi khung thành điểm.
def stage_1b(a):
    lst = WORK / "codetr_imgs.txt"
    items = list({n: (s, n) for s in ("val", "test", "final") for n in images_of(s)}.values())   # bỏ trùng (Kaggle vòng final: test = final)
    assert items, "không tìm thấy ảnh val / test / final (kiểm tra RIVA_IMG_DIR, RIVA_FINAL_IMG_DIR)"
    lst.write_text("".join(f"{s}\t{n}\t{image_path(n)}\n" for s, n in items))
    home = Path(os.environ["CODETR_HOME"]); env = os.environ.get("CODETR_CONDA_ENV", "codetr")
    if step(f"1B.1 Center-DETR suy luận {len(items)} ảnh (env {env}, thiết bị {a.codetr_device})", "codetr_raw.csv"):
        run("conda", "run", "--no-capture-output", "-n", env, "python", "-u", CTD / "infer_codetr.py",
            "--list", lst, "--out", WORK / "codetr_raw.csv", "--splits", "val", "test", "final", "--device", a.codetr_device,
            "--config", home / "Center-DETR" / "co_dino_5scale_swin_large_16e_o365tococo_yankong_a.py",
            "--ckpt", home / "Center-DETR" / "weights" / "epoch_22.pth", cwd=home / "Co-DETR")
    if step("1B.2 box theo lớp -> điểm tế bào (gộp <= 8 px, det = conf lớn nhất)", "cells_codetr.csv"):
        run(PY, CTD / "codetr_points.py", "--inp", WORK / "codetr_raw.csv", "--name", "codetr")
    if step("1B.3 nút -> nodes_codetr.csv", "nodes_codetr.csv"):
        run(PY, HERE / "t18_match_nodes.py", "--cells", "cells_codetr.csv", "--out", "nodes_codetr.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage 1: phát hiện tế bào")
    ap.add_argument("--part", default="AB", choices=["A", "B", "AB"], help="A = RT-DETR (ảnh train), B = Center-DETR (val / test / final)")
    ap.add_argument("--det", default="rtdetr_x_nbs16", help="tên run RT-DETR")
    ap.add_argument("--no_refine", action="store_true", help="bỏ bước hiệu chỉnh tâm U-Net (t16 / t17)")
    ap.add_argument("--codetr_device", default=os.environ.get("CODETR_DEVICE", "cuda:0"), help="'cpu' nếu GPU không chạy được torch 1.11 (RTX 50xx)")
    a = ap.parse_args()
    if "A" in a.part:
        stage_1a(a)
    if "B" in a.part:
        stage_1b(a)
    print("\n=== DONE STAGE 1", flush=True)
