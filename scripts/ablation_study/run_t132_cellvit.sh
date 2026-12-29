#!/bin/bash
# T132 · CellViT++ (SAM-H, pretrained H&E) tìm BẠCH CẦU trên ảnh Pap RIVA — 12 ảnh val, 3 cách: ảnh gốc / đổi màu 'giả H&E' / giả H&E + phóng 2x.
# Lần đầu: tạo env riêng 'cellvitpp' (torch cu128 cho RTX 5090 + cellvit 1.0.9; trọng số ~3 GB tự tải từ Zenodo về ~/.cache/cellvit).
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t132_cellvit.sh > logs/t132_cellvit.log 2>&1 &
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; source "$REPO/configs/riva_env.sh"; S="$REPO/src"
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda env list | grep -q "^cellvitpp "; then
  echo "=== 0 tạo env cellvitpp $(date +%T)"
  conda create -y -q -n cellvitpp python=3.12 && conda activate cellvitpp
  pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu128
  pip install -q cellvit==1.0.9 timm matplotlib
else
  conda activate cellvitpp
fi
python -c "import torch, cellvit; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
cd "$REPO"; source "$REPO/configs/riva_env.sh"
for v in "sam_raw:" "sam_he:--pseudo_he" "sam_he_x2:--pseudo_he --upscale 2"; do
  TAG=${v%%:*}; ARGS=${v#*:}
  echo "=== CellViT++ $TAG ($ARGS) $(date +%T)"
  python -u $S/ablation_study/t132_cellvit_wbc.py --model SAM --splits val --limit 12 --vis 12 --log_every 1 --tag $TAG $ARGS 2>&1 | grep -a --line-buffered -E "t132\]|->|Lizard|NuCLS|PanNuke|Error|Traceback|memory"
done
echo "=== DONE T132 $(date +%T)"
