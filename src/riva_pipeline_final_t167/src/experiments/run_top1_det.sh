#!/bin/bash
# DETECTOR "top1" = Co-DINO ViT-L của đội hạng 1 Track A (chỉ lấy VỊ TRÍ + điểm det, KHÔNG dùng lớp của họ; phân loại vẫn v5 -> v6 của mình).
# Bước 1 (file này): suy luận ảnh val + test + final -> raw -> điểm tế bào (cells_top1.csv) -> nodes_top1.csv -> so AP không phân lớp / recall với Co-DETR (Kong).
# GPU nếu còn >= MIN_FREE MiB trống, không thì CPU (rất chậm: ~1–2 phút / ảnh). Chạy từ repo, env riva đã kích hoạt:
#   nohup bash src/experiments/run_top1_det.sh > ~/riva/logs/top1_det.log 2>&1 &
set -o pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"; source "$SRC/riva_env.sh" 2>/dev/null || true
export PYTHONPATH="$SRC:$SRC/stage0:$SRC/stage1:$SRC/stage2:$SRC/stage3${PYTHONPATH:+:$PYTHONPATH}"
CODETR_HOME=${CODETR_HOME:-$HOME/riva/codetr}; ENV=${CODETR_CONDA_ENV:-codetr}; CK=${TOP1_CKPT:-$HOME/riva/top1/RIVA_Track_A_codetr_instance.pth}
CFG=$CODETR_HOME/Co-DETR/projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco_instance_isbi_a_final.py
W=${RIVA3_WORK:?thiếu RIVA3_WORK}; MIN_FREE=${MIN_FREE:-7000}
[ -f "$CK" ] || { echo "!! không thấy trọng số $CK"; exit 1; }
[ -f "$CFG" ] || { echo "!! chưa setup: bash src/stage1/co-detr/setup_top1.sh"; exit 1; }
# Chọn GPU hoặc CPU.
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1); DEV=cpu
[ -n "$FREE" ] && [ "$FREE" -ge "$MIN_FREE" ] && DEV=cuda:0
echo "== GPU trống ${FREE:-?} MiB -> thiết bị $DEV   $(date +%H:%M)"
# [1] Lập danh sách ảnh.
echo "== [1] danh sách ảnh val / test / final"
python - <<EOF
from config import WORK, images_of, image_path
items = list({n: (s, n) for s in ("val", "test", "final") for n in images_of(s)}.values())
(WORK / "top1_imgs.txt").write_text("".join(f"{s}\t{n}\t{image_path(n)}\n" for s, n in items)); print(len(items), "ảnh")
EOF
# [2] Chạy Co-DETR (đã có kết quả thì bỏ qua).
if [ ! -s "$W/top1_raw.csv" ] || [ -n "$REDO" ]; then
  echo "== [2] suy luận Co-DINO ViT-L (đội hạng 1)   $(date +%H:%M)"
  ( source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "$ENV"; cd "$CODETR_HOME/Co-DETR" && \
    python -u "$SRC/stage1/co-detr/infer_codetr.py" --config "$CFG" --ckpt "$CK" --list "$W/top1_imgs.txt" --out "$W/top1_raw.csv" \
      --splits val test final --device $DEV --max_per_img 300 --edge_fix ) || { echo "!! suy luận lỗi"; exit 1; }
else echo "== [2] đã có top1_raw.csv, bỏ qua (REDO=1 để chạy lại)"; fi
# [3] Đổi khung thành điểm nhân.
echo "== [3] box -> điểm tế bào (gộp <= 8 px, det = conf lớn nhất) -> nodes_top1.csv   $(date +%H:%M)"
python -u "$SRC/stage1/co-detr/codetr_points.py" --inp "$W/top1_raw.csv" --name top1 || exit 1
python -u "$SRC/stage1/t18_match_nodes.py" --cells cells_top1.csv --out nodes_top1.csv 2>&1 | tail -4
# [4] Chấm riêng detector.
echo "== [4] so detector trên val (AP không phân lớp, recall@15)"
python -u "$SRC/stage1/co-detr/eval_points.py" --names codetr top1
echo "=== DONE top1_det $(date +%H:%M)"
