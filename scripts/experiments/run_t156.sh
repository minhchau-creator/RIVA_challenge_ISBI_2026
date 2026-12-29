#!/bin/bash
# T156 — pipeline theo ý thầy (xem đầu file src/stage2/t156_advisor.py): Co-DETR top1 cố định -> UNI2-h (z của v5, sau thay bằng v5′)
#   + NuClick (point prompt) -> Confidence head -> cổng -> Tier66/hình thái qua Linear -> hợp nhất (concat | cross-attention) -> 9 lớp
#   -> khối điều chỉnh phân bố xác suất -> conf maxnorm. KHÔNG có v6 LightGBM, KHÔNG có T134.
#   nohup bash scripts/experiments/run_t156.sh > logs/t156.log 2>&1 &
source "$(dirname "$0")/../_common.sh"; set -o pipefail
SV=${SV:-ms_bgT1}; SFX=${SFX-b}; BUNDLE=${BUNDLE:-$HOME/riva/monai_bundles}; FUSES=${FUSES:-"concat xattn"}
[ -f "$W/t76/$SV/keepers.csv" ] && [ -f "$W/t76/$SV/z_train.npy" ] || { echo "!! thiếu $W/t76/$SV (keepers.csv / z_train.npy)"; exit 1; }
step "[prep] Tier66 + NuClick + nhãn Confidence cho mọi nút ($SV)"
python -u "$SRC/stage2/t156_advisor.py" prep --save $SV --bundle "$BUNDLE" 2>&1 | grep -a -v "Warning\|warn(" || exit 1
step "[mốc] cùng nút top1, cùng hậu xử lý: v5 (chưa head) và v6 LightGBM (chưa T134)"
python -u "$SRC/stage3/t51_submit.py" --preds MS_bgT1 --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out t156ref_v5_old 2>&1 | grep -a -E "mAP [0-9]" | sed 's/^/   v5 conf cũ: /'
T150_PREFIX=t156ref python -u "$SRC/experiments/t149_v6_conf.py" --write v6:maxnorm:1.25:1:1:8 2>&1 | grep -a -E "^->" | sed 's/^/   v6 LightGBM maxnorm: /'
for FU in $FUSES; do
  TAG=adv_$FU$SFX; NAME=ADV_${FU}${SFX}_$SV
  step "[train] $TAG (giai đoạn 3: hợp nhất + Confidence, giai đoạn 4: điều chỉnh phân bố)"
  python -u "$SRC/stage2/t156_advisor.py" train --save $SV --tag $TAG --fuse $FU ${EXTRA:-} 2>&1 | grep -a -E "nút train|== fold|epoch|-> fold|== adv|PCA|Error|Traceback" || exit 1
  step "[predict] $NAME"
  python -u "$SRC/stage2/t156_advisor.py" predict --save $SV --tag $TAG --name $NAME 2>&1 | grep -a -E "fold|->|Error|Traceback" || exit 1
  step "[nộp] $NAME: conf cũ (α1.25 γ1 τ1) + maxnorm τ1 / τ0"
  python -u "$SRC/stage3/t51_submit.py" --preds $NAME --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out t156${SFX}_${FU}_old 2>&1 | grep -a -E "mAP [0-9]|final:|Error|Traceback"
  V6_PRED=$NAME T150_PREFIX=t156${SFX}_$FU python -u "$SRC/experiments/t149_v6_conf.py" --write v6:maxnorm:1.25:1:1:8 v6:maxnorm:1.25:1:0:8 2>&1 | grep -a -E "^->|Error|Traceback"
done
cd "$RIVA3_OUT" && tar czf ~/riva/t156$SFX.tgz t156${SFX}_* && echo "-> ~/riva/t156$SFX.tgz"
step "DONE t156"
