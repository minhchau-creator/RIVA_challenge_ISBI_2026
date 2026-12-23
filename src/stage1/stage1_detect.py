"""STAGE 1 · PHẦN 1A — RT-DETR tạo NÚT CHO ẢNH TRAIN (tâm + điểm det, chưa phân lớp). Mỗi bước là một lệnh gọi script gốc với tham số cố định.

Tầng 1 của mô hình cuối (T167) có hai nhánh:
  1A · RT-DETR-X + P2 tự train trên RIVA train (file này) -> nodes.csv cho ẢNH TRAIN.
       Dùng để HỌC tầng 2: mẫu nền / mẫu dương mềm của v5 và nút train (OOF) cho head của thầy.
  1B · Co-DETR top 1 (đội jht010312, đóng băng) -> nodes_top1.csv cho ẢNH VAL / TEST / FINAL.
       Dùng để DỰ ĐOÁN. Chạy bằng experiments/run_top1_det.sh (cài môi trường bằng stage1/co-detr/setup_top1.sh), KHÔNG chạy trong file này.
       Co-DETR không chạy trên ảnh train: nó đã được train trên chính các ảnh đó nên điểm det trên train sẽ quá tự tin.
Mỗi bước tự bỏ qua nếu đã có kết quả (chạy lại được sau khi ngắt).

Chạy (từ gốc repo, sau khi đã có src/riva_env.sh):  bash src/stage1/stage1_detect.sh     (hoặc python src/stage1/stage1_detect.py)
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent                   # src/stage1
RTD = HERE / "rt-detr"                                   # code chạy RT-DETR (1A)
CTD = HERE / "co-detr"                                   # code Co-DETR (1B), chỉ để thêm vào PYTHONPATH
sys.path.insert(0, str(HERE.parent))                     # src (config.py)
from config import WORK   # noqa: E402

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
# PHẦN 1A. Ảnh TRAIN: train RT-DETR, lọc điểm yếu, ghép nhãn.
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
    if step("1A.5 bỏ điểm score < 0,001, đổi tên cột score -> det_score", "fused.csv"):
        run(PY, RTD / "t13_rtdetr.py", "filter", "--name", det)
    if step("1A.6 nút + nhãn ghép GT -> nodes.csv", "nodes.csv"):
        run(PY, HERE / "t18_match_nodes.py", "--cells", "fused.csv", "--out", "nodes.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage 1A: RT-DETR tạo nút cho ảnh train")
    ap.add_argument("--det", default="rtdetr_x_nbs16", help="tên run RT-DETR")
    a = ap.parse_args()
    stage_1a(a)
    print("\n=== DONE STAGE 1", flush=True)
