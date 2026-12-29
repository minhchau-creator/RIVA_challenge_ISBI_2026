#!/bin/bash
# T152 · Module ngữ cảnh trong-ảnh cho head phân lớp Co-DETR top1 (detector ĐÓNG BĂNG).
#   [1] danh sách ảnh  [2] dump query (GPU, env codetr, ~20–25 phút)  [3] học module (CPU)  [4] giải mã như mmdet (soft-NMS)  [5] chấm val + bootstrap  [6] file nộp
#   nohup bash scripts/experiments/run_t152.sh > logs/t152.log 2>&1 &
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"; source "$REPO/configs/riva_env.sh" 2>/dev/null || true
export PYTHONPATH="$SRC:$SRC/stage0:$SRC/stage1:$SRC/stage2:$SRC/stage3${PYTHONPATH:+:$PYTHONPATH}"
command -v python >/dev/null || { echo "!! chưa bật env: source ~/riva/activate.sh"; exit 1; }
W=${RIVA3_WORK:?thiếu RIVA3_WORK}; CODETR_HOME=${CODETR_HOME:-$HOME/riva/codetr_home}; ENV=${CODETR_CONDA_ENV:-codetr}
CK=${TOP1_CKPT:-$HOME/riva/top1/RIVA_Track_A_codetr_instance.pth}; CFG=$CODETR_HOME/Co-DETR/projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco_instance_isbi_a_final.py
FITS=${FITS:-"valcv train both"}; mkdir -p "$W/t152"
echo "== [1] danh sách ảnh   $(date +%H:%M)"
python - <<EOF || exit 1
from config import WORK, images_of, image_path
items = [(s, n) for s in ("train", "val", "test") for n in images_of(s)]
(WORK / "t152" / "imgs.txt").write_text("".join(f"{s}\t{n}\t{image_path(n)}\n" for s, n in items)); print("  ", len(items), "ảnh")
EOF
if [ ! -s "$W/t152/dump_train.npz" ] || [ ! -s "$W/t152/dump_val.npz" ] || [ ! -s "$W/t152/dump_test.npz" ] || [ -n "$REDO" ]; then
  echo "== [2] dump query top1 (đóng băng) — đợi GPU trống >= 7000 MiB   $(date +%H:%M)"
  while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt 7000 ]; do sleep 10; done
  ( source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "$ENV"; cd "$CODETR_HOME/Co-DETR" && \
    python -u "$SRC/stage1/co-detr/t152_dump_queries.py" --config "$CFG" --ckpt "$CK" --list "$W/t152/imgs.txt" --out "$W/t152" --splits val test train --edge_fix ) || { echo "!! dump lỗi"; exit 1; }
else echo "== [2] đã có dump (REDO=1 để làm lại)"; fi
for f in $FITS; do
  echo; echo "######## [3] học module ngữ cảnh fit=$f   $(date +%H:%M)"
  python -u "$SRC/experiments/t152_ctx_head.py" --fit $f 2>&1 | grep -a -v "Encountered more than" || echo "!! t152 fit=$f lỗi"
done
echo; echo "== [4] giải mã như mmdet (soft-NMS, CPU, env codetr): t152base (Δ = 0, phải ≈ top1_raw) + từng fit   $(date +%H:%M)"
NAMES="t152base"
( source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "$ENV"; cd "$CODETR_HOME/Co-DETR" && \
  python -u "$SRC/stage1/co-detr/t152_decode.py" --config "$CFG" --dump "$W/t152" --work "$W" --name t152base --edge_fix && \
  for f in $FITS; do if [ -s "$W/t152/delta_$f.npz" ]; then python -u "$SRC/stage1/co-detr/t152_decode.py" --config "$CFG" --dump "$W/t152" --work "$W" --name t152_$f --delta delta_$f.npz --edge_fix || exit 1; fi; done ) || { echo "!! giải mã lỗi"; exit 1; }
for f in $FITS; do if [ -s "$W/t152_${f}_raw.csv" ]; then NAMES="$NAMES t152_$f"; fi; done
echo; echo "== [5] chấm val: AP từng lớp + lỗi thứ bậc + bootstrap so với t152base   $(date +%H:%M)"
python -u "$SRC/experiments/t144_det_compare.py" --dets top1:top1_raw.csv $(for n in $NAMES; do echo -n "$n:${n}_raw.csv "; done) --ref t152base --boot ${BOOT:-100} 2>&1 | grep -a -v "Encountered more than"
echo; echo "== [6] file nộp chỉ-detector   $(date +%H:%M)"
for n in $NAMES; do DET=$n MODE=det bash "$REPO/scripts/experiments/run_det_kaggle.sh" | grep -a -E "val|final:|!!"; done
echo "=== DONE t152 $(date +%H:%M)"
