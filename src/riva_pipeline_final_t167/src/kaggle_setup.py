"""Chuẩn bị chạy pipeline trên KAGGLE NOTEBOOK (không cần conda, không cần server).
1. Dò trong /kaggle/input: thư mục nhãn (train.csv + val.csv), ảnh (train/ val/ test/), ảnh test final, và dataset kết quả trung gian
   'riva-artifacts' (nén từ server: nodes*.csv, ms_bg/, stage4/, t76/ ...).
2. Chép kết quả trung gian sang /kaggle/working/work (vì /kaggle/input chỉ đọc).
3. Ghi src/riva_env.sh trỏ đúng đường dẫn Kaggle; cài thư viện còn thiếu.
Đường dẫn dò sai -> ép bằng tham số, ví dụ:  python src/kaggle_setup.py --final_dir /kaggle/input/riva-final/test
Chạy (ô notebook, từ gốc repo):  !python src/kaggle_setup.py          (dữ liệu cuộc thi tải bằng kaggle API vào /kaggle/tmp/riva hoặc gắn qua Add Input)
"""
# THƯ VIỆN
import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Thư mục của Kaggle: input chỉ đọc, working ghi được.
INP, WORKING = Path("/kaggle/input"), Path("/kaggle/working")   # đổi được bằng --input / --working (chạy thử ngoài Kaggle)
SRC = Path(__file__).resolve().parent


# Đếm số ảnh png trong một thư mục.
def pngs(d):
    return len(list(d.glob("*.png"))) if d.is_dir() else 0


# Duyệt mọi thư mục con.
def walk(roots):
    """Mọi thư mục dưới các gốc (đi theo cả symlink)."""
    for r in roots:
        for dp, dn, fn in os.walk(r, followlinks=True):
            yield Path(dp), fn


# Tự dò xem nhãn, ảnh, ảnh final và kết quả trung gian nằm ở đâu.
def find(a):
    roots = [Path(r) for r in a.data_roots if Path(r).exists()]
    dirs = []
    for r in roots:                                                        # dừng ở gốc đầu tiên đã có đủ nhãn + ảnh (tránh duyệt /kaggle/input rất lớn)
        dirs += list(walk([r]))
        if any("train.csv" in fn and "val.csv" in fn for _, fn in dirs) and any(pngs(d / "train") and pngs(d / "val") for d, _ in dirs):
            break
    ann = a.ann_dir or next((str(d) for d, fn in dirs if "train.csv" in fn and "val.csv" in fn), "")
    img = a.img_dir or next((str(d) for d, _ in dirs if pngs(d / "train") and pngs(d / "val")), "")
    art = a.artifacts or next((str(d) for d, fn in walk([INP]) if "nodes_codetr.csv" in fn), "")
    if not a.final_dir:                                                    # ảnh final: thư mục có .png ngoài train / val của bộ ảnh chính
        skip = {str(Path(img) / s) for s in ("train", "val")} if img else set()
        cand = [(str(d), sum(f.endswith(".png") for f in fn)) for d, fn in dirs if any(f.endswith(".png") for f in fn) and str(d) not in skip]
        print("[kaggle] thư mục ảnh ngoài train/val (ứng viên ảnh FINAL):", cand[:10])
        final = cand[0][0] if len(cand) == 1 else ""
    else:
        final = a.final_dir
    return ann, img, final, art


# Luồng chính: dò dữ liệu -> chép kết quả trung gian -> ghi riva_env.sh -> cài thư viện thiếu.
def main(a):
    global INP, WORKING
    INP, WORKING = Path(a.input), Path(a.working)
    ann, img, final, art = find(a)
    if not art and any(f.startswith("riva-artifacts-part") and f.endswith(".zip") for _, fn in walk([INP]) for f in fn):
        art = "(file zip, sẽ giải nén)"
    print(f"[kaggle] nhãn: {ann or 'KHÔNG THẤY'}\n[kaggle] ảnh: {img or 'KHÔNG THẤY'} "
          f"({', '.join(f'{s} {pngs(Path(img) / s)}' for s in ('train', 'val', 'test')) if img else ''})\n"
          f"[kaggle] ảnh final: {final or 'KHÔNG THẤY -> thêm --final_dir'} ({pngs(Path(final)) if final else 0} ảnh)\n[kaggle] kết quả trung gian: {art or 'KHÔNG THẤY (chưa gắn dataset riva-artifacts, hoặc Kaggle chưa xử lý xong)'}")
    if not art:
        print("[kaggle] nội dung /kaggle/input:", [str(d) for d, _ in walk([INP])][:15])
    work, out = WORKING / "work", WORKING / "outputs"
    work.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    zips = sorted(d / f for d, fn in walk([INP]) for f in fn if f.startswith("riva-artifacts-part") and f.endswith(".zip"))
    if zips and not (work / "nodes_codetr.csv").exists():                  # Kaggle giữ nguyên file zip (upload qua API) -> tự giải nén
        import zipfile
        for z in zips:
            print("[kaggle] giải nén", z, "->", work, flush=True); zipfile.ZipFile(z).extractall(work)
    if art and Path(art).exists() and not (work / "nodes_codetr.csv").exists():
        # dataset có thể gồm nhiều file zip (riva-artifacts-part*.zip); Kaggle giải nén mỗi zip vào thư mục riêng HOẶC thẳng vào gốc dataset
        # -> gộp mọi phần vào work (mỗi zip chứa đường dẫn tương đối so với RIVA3_WORK: nodes.csv, ms_bg/, t76/ms_bg/, stage4/ ...)
        root = Path(art)
        while root.parent != INP and INP in root.parents and not root.name.startswith("riva-artifacts"):
            root = root.parent
        if root.name.startswith("riva-artifacts-part"):                   # thư mục giải nén của 1 phần -> lấy thư mục dataset chứa nó
            root = root.parent
        parts = [d for d in root.iterdir() if d.is_dir() and d.name.startswith("riva-artifacts")] or [root]
        if root not in parts and any(f.is_file() for f in root.iterdir()):
            parts.append(root)
        for d in parts:
            print("[kaggle] chép", d, "->", work, flush=True)
            for c in d.iterdir():
                if c.is_dir() and c.name.startswith("riva-artifacts"):
                    continue
                (shutil.copytree(c, work / c.name, dirs_exist_ok=True) if c.is_dir() else shutil.copy(c, work / c.name))
        lg = work / "logs"                                                 # codetr_raw_*.csv của server nằm trong logs/
        for f in lg.glob("codetr_raw_*.csv") if lg.exists() else []:
            shutil.copy(f, work / f.name)
    miss = [f for f in ("nodes.csv", "nodes_codetr.csv", "label_bias.json", "ms_bg", "t76/ms_bg", "t76/ms_bgC", "stage4/pred_MS_bgC_t90_flat_allR_cw0.csv") if not (work / f).exists()]
    print(f"[kaggle] THIẾU kết quả trung gian: {miss}") if miss else print("[kaggle] đủ kết quả trung gian")
    env = f"""# tạo bởi src/kaggle_setup.py
export RIVA_IMG_DIR={img}
export RIVA_ANN_DIR={ann}
export RIVA_FINAL_IMG_DIR={final}
export RIVA3_WORK={work}
export RIVA3_OUT={out}
export RIVA_MASK_DIR={work}/RIVA_mask
export RIVA_UNI2_DIR={WORKING}/uni2-h
export CODETR_HOME={WORKING}/codetr_home
export RIVA_CONDA_ENV=none
"""
    (SRC / "riva_env.sh").write_text(env); print("[kaggle] ->", SRC / "riva_env.sh")
    need = [m for m, pkg in (("torchmetrics", "torchmetrics"), ("pycocotools", "pycocotools"), ("timm", "timm"), ("skimage", "scikit-image"))
            if importlib.util.find_spec(m) is None]
    pkgs = {"torchmetrics": "torchmetrics", "pycocotools": "pycocotools", "timm": "timm", "skimage": "scikit-image"}
    if need:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *[pkgs[m] for m in need]], check=False)
    print("[kaggle] xong. Kiểm tra: !bash src/stage0/stage0_prepare.sh && bash src/stage3/stage3_postprocess.sh", flush=True)


# Đọc tham số dòng lệnh.
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("ann_dir", "img_dir", "final_dir", "artifacts"):
        ap.add_argument(f"--{k}", default="")
    ap.add_argument("--input", default="/kaggle/input"); ap.add_argument("--working", default="/kaggle/working")
    ap.add_argument("--data_roots", nargs="+", default=["/kaggle/tmp/riva", "/kaggle/input"], help="nơi tìm dữ liệu cuộc thi (tải bằng kaggle API hoặc Add Input)")
    main(ap.parse_args())
