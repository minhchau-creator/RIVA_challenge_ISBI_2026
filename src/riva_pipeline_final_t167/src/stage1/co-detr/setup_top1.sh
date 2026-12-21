#!/bin/bash
# Env cho Co-DETR ViT-L của ĐỘI HẠNG 1 Track A (peter-fei/ISBI-RIVA, team jht010312): torch 1.11 cu113 + mmcv-full 1.6.1 + Sense-X/Co-DETR (có ViT + SFP),
# thêm fvcore / einops cho backbone ViT. Config của họ tải từ GitHub vào Co-DETR/projects/configs/co_dino_vit/ (cần đúng chỗ vì _base_ tương đối).
# Trọng số KHÔNG tải ở đây: đặt sẵn tại $TOP1_CKPT (mặc định ~/riva/top1/RIVA_Track_A_codetr_instance.pth).
# Chạy:  bash src/stage1/co-detr/setup_top1.sh
set -e
# Đường dẫn và tên môi trường.
CODETR_HOME=${CODETR_HOME:-$HOME/riva/codetr}; ENV=${CODETR_CONDA_ENV:-codetr}
source "$(conda info --base)/etc/profile.d/conda.sh"; mkdir -p "$CODETR_HOME"; cd "$CODETR_HOME"
# Chưa có môi trường thì tạo.
if ! conda env list | grep -q "^$ENV "; then
  echo "== tạo env $ENV (python 3.9)"; conda create -y -q -n "$ENV" python=3.9
fi
conda activate "$ENV"
# Cài torch và mmcv đúng phiên bản.
python -c "import torch; assert torch.__version__.startswith('1.11')" 2>/dev/null || { echo "== cài torch 1.11 cu113"; pip install -q torch==1.11.0+cu113 torchvision==0.12.0+cu113 -f https://download.pytorch.org/whl/torch_stable.html; }
python -c "import mmcv; assert mmcv.__version__ == '1.6.1'" 2>/dev/null || { echo "== cài mmcv-full 1.6.1"; pip install -q mmcv-full==1.6.1 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11/index.html; }
pip install -q timm==0.6.13 fairscale==0.4.13 numpy==1.23.0 pycocotools opencv-python-headless pandas scipy fvcore einops terminaltables matplotlib six "setuptools<70"
# Tải mã nguồn Co-DETR.
[ -d Co-DETR ] || { echo "== clone Co-DETR"; git clone -q https://github.com/Sense-X/Co-DETR.git; }
# KHÔNG pip install -e (hay lỗi với setuptools mới): mmdet 2.x thuần Python, dùng thẳng thư mục Co-DETR (chạy từ trong đó / PYTHONPATH)
export PYTHONPATH="$CODETR_HOME/Co-DETR${PYTHONPATH:+:$PYTHONPATH}"
# Tải file cấu hình của đội hạng 1.
C=Co-DETR/projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco_instance_isbi_a_final.py
[ -f "$C" ] || curl -fsSL https://raw.githubusercontent.com/peter-fei/ISBI-RIVA/main/co_dino_5scale_vit_large_coco_instance_isbi_a_final.py -o "$C"
sed -i "s#^load_from = .*#load_from = None#" "$C"
# Kiểm tra cài đặt và cấu hình.
( cd Co-DETR && python -c "import torch, mmcv, mmdet; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| mmcv', mmcv.__version__, '| mmdet', mmdet.__version__)" )
python -c "
import sys; sys.path.insert(0, 'Co-DETR')
import mmdet, projects  # noqa: đăng ký ViT / SFP / CoDETR
from mmcv import Config; c = Config.fromfile('$C'); print('config OK | backbone', c.model.backbone.type, '| lớp', c.model.query_head.num_classes, '| max_per_img', c.model.test_cfg[0]['max_per_img'])"
echo "=== DONE setup_top1"
