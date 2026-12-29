#!/bin/bash
# T138 · kiểm tra rò val của đội hạng 1, KHÔNG train: checkpoint của họ suy luận thêm 828 ảnh TRAIN -> so mAP train vs val (t138_top1_leak_check.py).
# Cần: đã chạy run_top1_det.sh (có top1_raw.csv cho val / test / final). GPU nếu còn >= MIN_FREE MiB trống, không thì CPU (~1–2 phút / ảnh).
#   nohup bash scripts/experiments/run_t138.sh > logs/t138.log 2>&1 &
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"; source "$REPO/configs/riva_env.sh" 2>/dev/null || true
export PYTHONPATH="$SRC:$SRC/stage0:$SRC/stage1:$SRC/stage2:$SRC/stage3${PYTHONPATH:+:$PYTHONPATH}"
CODETR_HOME=${CODETR_HOME:-$HOME/riva/codetr}; ENV=${CODETR_CONDA_ENV:-codetr}; CK=${TOP1_CKPT:-$HOME/riva/top1/RIVA_Track_A_codetr_instance.pth}
CFG=$CODETR_HOME/Co-DETR/projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco_instance_isbi_a_final.py
W=${RIVA3_WORK:?thiếu RIVA3_WORK}; MIN_FREE=${MIN_FREE:-7000}
[ -f "$CK" ] || { echo "!! không thấy trọng số $CK"; exit 1; }
[ -s "$W/top1_raw.csv" ] || { echo "!! chưa có $W/top1_raw.csv (chạy run_top1_det.sh trước)"; exit 1; }
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1); DEV=cpu
[ -n "$FREE" ] && [ "$FREE" -ge "$MIN_FREE" ] && DEV=cuda:0
echo "== GPU trống ${FREE:-?} MiB -> thiết bị $DEV   $(date +%H:%M)"
python - <<EOF
from config import WORK, images_of, image_path
(WORK / "top1_imgs_train.txt").write_text("".join(f"train\t{n}\t{image_path(n)}\n" for n in images_of("train"))); print(len(images_of("train")), "ảnh train")
EOF
[ -n "$REDO" ] && rm -f "$W/top1_raw_train.csv"
if [ "$(python -c "import pandas as p;print(p.read_csv('$W/top1_raw_train.csv').image_filename.nunique())" 2>/dev/null)" != 828 ] || [ -n "$REDO" ]; then
  echo "== [1] suy luận checkpoint đội hạng 1 trên ảnh TRAIN (cùng tham số như val / test)   $(date +%H:%M)"
  ( source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "$ENV"; cd "$CODETR_HOME/Co-DETR" && \
    python -u "$SRC/stage1/co-detr/infer_codetr.py" --config "$CFG" --ckpt "$CK" --list "$W/top1_imgs_train.txt" --out "$W/top1_raw_train.csv" \
      --splits train --device $DEV --max_per_img 300 --edge_fix --resume ) || { echo "!! suy luận lỗi"; exit 1; }
else echo "== [1] đã có top1_raw_train.csv, bỏ qua (REDO=1 để chạy lại)"; fi
echo "== [2] mAP train vs val   $(date +%H:%M)"
python -u "$SRC/experiments/t138_top1_leak_check.py" ${EXTRA:+--extra $EXTRA}
echo "=== DONE t138 $(date +%H:%M)"
