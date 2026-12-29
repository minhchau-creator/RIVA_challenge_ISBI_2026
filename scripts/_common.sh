#!/bin/bash
# Dùng chung cho mọi stage (không chạy trực tiếp): đường dẫn, nạp riva_env.sh, kích hoạt conda env chính, PYTHONPATH = src + các thư mục stage (module stage 2 import theo gói: stage2.<thư mục con>.<file>).
# Xác định thư mục scripts/ (SCRIPTS), thư mục gốc dự án (REPO) và src/ (SRC).
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$SCRIPTS/.." && pwd)"; SRC="$REPO/src"
# Nạp các đường dẫn khai báo trong riva_env.sh; thiếu file này thì dừng ngay.
[ -f "$REPO/configs/riva_env.sh" ] || { echo "LỖI: thiếu $REPO/configs/riva_env.sh (cp configs/riva_env.example.sh configs/riva_env.sh rồi sửa đường dẫn)"; exit 1; }
source "$REPO/configs/riva_env.sh"
# Bật môi trường conda chính.
if [ "${RIVA_CONDA_ENV:-riva}" != none ] && command -v conda >/dev/null; then       # Kaggle / Colab: RIVA_CONDA_ENV=none -> dùng python sẵn có
  source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "${RIVA_CONDA_ENV:-riva}"
fi
# Cho phép file ở thư mục này import được file ở thư mục khác.
export PYTHONPATH="$SRC:$SRC/stage0:$SRC/stage1:$SRC/stage1/rt-detr:$SRC/stage1/co-detr:$SRC/stage3${PYTHONPATH:+:$PYTHONPATH}"   # module của stage này import được module stage khác
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
# Tạo sẵn các thư mục làm việc.
W="$RIVA3_WORK"; mkdir -p "$W" "$RIVA3_OUT" "$REPO/logs"; cd "$REPO"
# Hàm step: in tiêu đề mỗi bước kèm giờ, để dễ đọc log.
step() { echo; echo "=== $* $(date +%T)"; }
