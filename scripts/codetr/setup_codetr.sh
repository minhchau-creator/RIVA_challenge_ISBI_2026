#!/bin/bash
# Dựng môi trường RIÊNG cho Co-DETR (mmcv-full 1.6.1 + torch 1.11 cu113, như environment.yml của Center-DETR) + tải trọng số Track A (2.83 GB).
# Chạy từ gốc repo (đã đặt CODETR_HOME):  bash scripts/codetr/setup_codetr.sh 2>&1 | tee logs/codetr_setup.log
set -e
mkdir -p "${CODETR_HOME:-$HOME/codetr_home}"; cd "${CODETR_HOME:-$HOME/codetr_home}"
source "$(conda info --base)/etc/profile.d/conda.sh"
echo "=== 1/4 conda env codetr $(date +%T)"
conda env list | grep -q "^codetr " || conda create -y -n codetr python=3.9
conda activate codetr
pip install -q torch==1.11.0+cu113 torchvision==0.12.0+cu113 -f https://download.pytorch.org/whl/torch_stable.html
pip install -q mmcv-full==1.6.1 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11/index.html
pip install -q timm==0.6.13 fairscale==0.4.13 numpy==1.23.0 pycocotools opencv-python-headless pandas scipy
echo "=== 2/4 Co-DETR + Center-DETR $(date +%T)"
[ -d Co-DETR ] || git clone https://github.com/Sense-X/Co-DETR.git
[ -d Center-DETR ] || git clone https://github.com/YanKong0408/Center-DETR.git
cd Co-DETR && pip install -q -e . && cd ..
echo "=== 3/4 trọng số Track A $(date +%T)"
mkdir -p Center-DETR/weights
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python -c "from huggingface_hub import hf_hub_download as d; print(d('yankon0408/ISBI-2026-RIVA-track-A', 'epoch_22.pth', local_dir='Center-DETR/weights'))" \
  || (pip install -q huggingface_hub && env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python -c "from huggingface_hub import hf_hub_download as d; print(d('yankon0408/ISBI-2026-RIVA-track-A', 'epoch_22.pth', local_dir='Center-DETR/weights'))")
echo "=== 4/4 kiểm tra $(date +%T)"
python -c "import torch, mmcv, mmdet; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| mmcv', mmcv.__version__, '| mmdet', mmdet.__version__)"
ls -la Center-DETR/weights Center-DETR/*.py
echo "=== DONE $(date +%T)"
