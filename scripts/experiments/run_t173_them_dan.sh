#!/bin/bash
# T173 — ablation THÊM DẦN trong khối hiệu chỉnh. Chỉ học 2 biến thể còn thiếu, cùng cấu hình T169 (1500 bước, w = 0,1):
#   add0 : tắt M, R, A  -> khối hiệu chỉnh tối thiểu (ý kiến v5 + Confidence)
#   addM : tắt R, A     -> thêm nhánh M (hình thái nhân, tầng 2b)
# Hai mức sau đã có: thêm R = E2E_T169_noA, thêm A = E2E_T167_FULL (mô hình đầy đủ).
source "$(dirname "$0")/../_common.sh"; set -o pipefail
D="$W/t76/ms_bgT1"; CACHE="$D/e2e_full/cache_f0.npz"
COMMON="--init_fold 0 --save ms_bgT1 --base MS_bgT1 --w 0.1"
# Dùng được cả tên file mới (stage3) lẫn tên cũ (stage2) trên server.
if [ -f "$SRC/stage3/train_end_to_end.py" ]; then E2E="$SRC/stage3/train_end_to_end.py"
elif [ -f "$SRC/stage2/t167_e2e_train.py" ]; then E2E="$SRC/stage2/t167_e2e_train.py"; COMMON="--full $COMMON"
else echo "!!! không tìm thấy script học đầu-cuối"; exit 1; fi
echo "== dùng $E2E"
for v in "add0|mra" "addM|ra"; do
  nm=${v%%|*}; off=${v#*|}; TAG=abl_$nm; NAME=E2E_T173_$nm
  [ -f "$RIVA3_OUT/${NAME}_w0.1/results_final.csv" ] && { echo "== $nm đã xong, bỏ qua"; continue; }
  mkdir -p "$D/$TAG"
  [ -f "$CACHE" ] && [ ! -e "$D/$TAG/cache_f0.npz" ] && ln -s "$CACHE" "$D/$TAG/cache_f0.npz"
  step "$nm: học 1500 bước, tắt nhánh [$off]"
  if [ ! -f "$D/$TAG/full_i0.pt" ]; then
    python -u "$E2E" train $COMMON --enc ms_bgT1 --tag $TAG --steps 1500 --ablate $off || { echo "!!! LỖI train $nm"; exit 1; }
  fi
  step "$nm: dự đoán val + final"
  python -u "$E2E" predict $COMMON --tag $TAG --members full_i0 --name $NAME || { echo "!!! LỖI predict $nm"; exit 1; }
done
step "Bảng val, w 0.1, bootstrap theo slide 200 lần, mốc = add0"
python -u "$SRC/experiments/t160_fuse.py" --src add0=E2E_T173_add0 addM=E2E_T173_addM addMR=E2E_T169_noA full=E2E_T167_FULL --w_fixed 0.1 --ref add0 --nboot 200
ls -la "$RIVA3_OUT"/E2E_T173_*_w0.1/results_final.csv
echo "=== DONE T173 $(date +%T)"
