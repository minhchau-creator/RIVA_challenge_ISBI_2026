#!/bin/bash
# Env RIÊNG cho Center-DETR / Co-DETR (mmcv-full 1.6.1 + torch 1.11 cu113 như Center-DETR) + tải trọng số Track A của đội Yan Kong (2.83 GB, HF yankon0408/ISBI-2026-RIVA-track-A).
# LƯU Ý: torch 1.11 KHÔNG chạy GPU dòng RTX 50xx (sm_120) -> đặt CODETR_DEVICE=cpu khi chạy stage 1B (~55 s / ảnh) hoặc dùng GPU đời cũ hơn.
# Chạy từ gốc repo:  bash src/stage1/co-detr/setup_codetr_env.sh
# Nạp đường dẫn.
SRC="$(cd "$(dirname "$0")/../.." && pwd)"; source "$SRC/riva_env.sh"; set -e
# Tạo môi trường conda riêng.
source "$(conda info --base)/etc/profile.d/conda.sh"; mkdir -p "$CODETR_HOME"; cd "$CODETR_HOME"
conda env list | grep -q "^${CODETR_CONDA_ENV:-codetr} " || conda create -y -n "${CODETR_CONDA_ENV:-codetr}" python=3.9
conda activate "${CODETR_CONDA_ENV:-codetr}"
# Cài đúng phiên bản thư viện cũ mà Co-DETR cần.
pip install -q torch==1.11.0+cu113 torchvision==0.12.0+cu113 -f https://download.pytorch.org/whl/torch_stable.html
pip install -q mmcv-full==1.6.1 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11/index.html
pip install -q timm==0.6.13 fairscale==0.4.13 numpy==1.23.0 pycocotools opencv-python-headless pandas scipy huggingface_hub
# Tải mã nguồn Co-DETR và Center-DETR.
[ -d Co-DETR ] || git clone https://github.com/Sense-X/Co-DETR.git
[ -d Center-DETR ] || git clone https://github.com/YanKong0408/Center-DETR.git
( cd Co-DETR && pip install -q -e . --no-build-isolation )
# Tải trọng số.
mkdir -p Center-DETR/weights
[ -f Center-DETR/weights/epoch_22.pth ] || HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python -c "from huggingface_hub import hf_hub_download as d; print(d('yankon0408/ISBI-2026-RIVA-track-A', 'epoch_22.pth', local_dir='Center-DETR/weights'))"
# Kiểm tra cài đặt.
python -c "import torch, mmcv, mmdet; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| mmcv', mmcv.__version__, '| mmdet', mmdet.__version__)"
ls -la Center-DETR/weights
echo "=== DONE setup Co-DETR"
