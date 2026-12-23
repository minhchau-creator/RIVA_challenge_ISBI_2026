#!/bin/bash
# Env cho Co-DETR ViT-L của ĐỘI HẠNG 1 Track A (peter-fei/ISBI-RIVA, team jht010312).
#   - torch 1.11 cu113 + mmcv-full 1.6.1 + mã nguồn Sense-X/Co-DETR (có ViT + SFP), thêm fvcore / einops cho backbone ViT.
#   - Config của họ tải từ GitHub vào Co-DETR/projects/configs/co_dino_vit/ (phải đúng chỗ vì _base_ là đường dẫn tương đối).
#   - Trọng số KHÔNG tải ở đây: đặt sẵn tại $TOP1_CKPT (mặc định ~/riva/top1/RIVA_Track_A_codetr_instance.pth).
# Chạy một lần:  bash src/stage1/co-detr/setup_top1.sh
# Chạy lại được: bước nào đã làm xong thì bỏ qua.

set -e    # có lệnh nào lỗi thì dừng ngay


# ===== BƯỚC 1. Đường dẫn và tên môi trường =====
CODETR_HOME=${CODETR_HOME:-$HOME/riva/codetr}      # thư mục chứa mã nguồn Co-DETR
ENV=${CODETR_CONDA_ENV:-codetr}                     # tên môi trường conda

source "$(conda info --base)/etc/profile.d/conda.sh"    # để dùng được lệnh 'conda activate' trong script
mkdir -p "$CODETR_HOME"
cd "$CODETR_HOME"


# ===== BƯỚC 2. Tạo môi trường conda (nếu chưa có) =====
if ! conda env list | grep -q "^$ENV "; then
  echo "== tạo env $ENV (python 3.9)"
  conda create -y -q -n "$ENV" python=3.9
fi
conda activate "$ENV"


# ===== BƯỚC 3. Cài torch 1.11 (nếu chưa đúng phiên bản) =====
if ! python -c "import torch; assert torch.__version__.startswith('1.11')" 2>/dev/null; then
  echo "== cài torch 1.11 cu113"
  pip install -q \
    torch==1.11.0+cu113 \
    torchvision==0.12.0+cu113 \
    -f https://download.pytorch.org/whl/torch_stable.html
fi


# ===== BƯỚC 4. Cài mmcv-full 1.6.1 (nếu chưa đúng phiên bản) =====
if ! python -c "import mmcv; assert mmcv.__version__ == '1.6.1'" 2>/dev/null; then
  echo "== cài mmcv-full 1.6.1"
  pip install -q \
    mmcv-full==1.6.1 \
    -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11/index.html
fi


# ===== BƯỚC 5. Cài các gói phụ =====
pip install -q \
  timm==0.6.13 \
  fairscale==0.4.13 \
  numpy==1.23.0 \
  pycocotools \
  opencv-python-headless \
  pandas \
  scipy \
  fvcore \
  einops \
  terminaltables \
  matplotlib \
  six \
  "setuptools<70"


# ===== BƯỚC 6. Tải mã nguồn Co-DETR (nếu chưa có) =====
if [ ! -d Co-DETR ]; then
  echo "== clone Co-DETR"
  git clone -q https://github.com/Sense-X/Co-DETR.git
fi

# KHÔNG pip install -e (hay lỗi với setuptools mới): mmdet 2.x thuần Python,
# dùng thẳng thư mục Co-DETR (chạy từ trong thư mục đó, hoặc qua PYTHONPATH).
export PYTHONPATH="$CODETR_HOME/Co-DETR${PYTHONPATH:+:$PYTHONPATH}"


# ===== BƯỚC 7. Tải file cấu hình của đội hạng 1 (nếu chưa có) =====
CONFIG=Co-DETR/projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco_instance_isbi_a_final.py

if [ ! -f "$CONFIG" ]; then
  curl -fsSL \
    https://raw.githubusercontent.com/peter-fei/ISBI-RIVA/main/co_dino_5scale_vit_large_coco_instance_isbi_a_final.py \
    -o "$CONFIG"
fi

# Trọng số nạp riêng bằng --ckpt lúc suy luận, nên bỏ đường dẫn load_from trong config.
sed -i "s#^load_from = .*#load_from = None#" "$CONFIG"


# ===== BƯỚC 8. Kiểm tra cài đặt =====
# 8a. In phiên bản torch / mmcv / mmdet và xem có GPU không.
(
  cd Co-DETR
  python -c "import torch, mmcv, mmdet; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| mmcv', mmcv.__version__, '| mmdet', mmdet.__version__)"
)

# 8b. Nạp thử file cấu hình: in loại backbone, số lớp (phải là 8) và số hộp tối đa mỗi ảnh.
python -c "
import sys; sys.path.insert(0, 'Co-DETR')
import mmdet, projects  # noqa: đăng ký ViT / SFP / CoDETR
from mmcv import Config
c = Config.fromfile('$CONFIG')
print('config OK | backbone', c.model.backbone.type, '| lớp', c.model.query_head.num_classes, '| max_per_img', c.model.test_cfg[0]['max_per_img'])"

echo "=== DONE setup_top1"
