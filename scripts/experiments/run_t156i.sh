#!/bin/bash
# T156i — head của thầy KHÔNG nhận điểm det (--no_det: c = p_tb của v5). Lý do: T156h đạt 96 % mốc v6 trên CV (nút RT-DETR) nhưng chỉ ~35 %
#   lợi của v6 trên val (nút Co-DETR); v6 không dùng det, head thì có (det RT-DETR lúc train ≠ det Co-DETR lúc val/test; --cls_only không cần det).
#   train 2 cấu hình song song (~27 phút) -> tổng hợp CV -> predict -> val 4 công thức conf (± T134, pow1 / maxnorm) -> so với T156h và v6.
#   nohup bash scripts/experiments/run_t156i.sh > logs/t156i.log 2>&1 &
source "$(dirname "$0")/../_common.sh"; set -o pipefail
SV=${SV:-ms_bgT1}
declare -A CFG=(
  [r_vk_nd]="--branches r --v5_in --kl 1 --no_det"
  [mrel_r_vk_nd]="--branches mr --m_rel --v5_in --kl 1 --no_det"
)
NAMES="r_vk_nd mrel_r_vk_nd"
mkdir -p "$REPO/logs/t156i"
step "[train] $NAMES song song; log: $REPO/logs/t156i/<tên>.log (xem: tail -f $REPO/logs/t156i/r_vk_nd.log)"
for N in $NAMES; do
  ( eval python -u "$SRC/stage2/t156_advisor.py" train --save $SV --tag adv_h_$N --fuse concat --img_ctx --cls_only ${CFG[$N]} > "$REPO/logs/t156i/$N.log" 2>&1
    echo "   xong [$N] $(date +%T) ($(grep -a -c 'epoch' "$REPO/logs/t156i/$N.log") dòng epoch)" ) &
done
wait
for N in $NAMES; do grep -a -q "== adv_h_$N" "$REPO/logs/t156i/$N.log" || { echo "!! [$N] lỗi:"; grep -a -E "Error|Traceback" -A3 "$REPO/logs/t156i/$N.log" | head -8; exit 1; }; done
step "[CV] mAP 'chỉ lớp' − v5, TB 5 fold (T156h có det: r_vk +.0123, mrel_r_vk +.0116; mốc v6 +.0128)"
python - "r_vk_nd mrel_r_vk_nd r_vk mrel_r_vk" <<'EOF'
import sys
import pandas as pd
from t76_gnn_context import RES
for n in sys.argv[1].split():
    h = pd.read_csv(RES / f"adv_h_{n}_history.csv"); h["g"] = h.map_cls - h.map_v5
    s3, s4 = h[h.stage.astype(str) == "3"], h[h.stage.astype(str) == "4"]; b4 = s4.loc[s4.groupby("fold").g.idxmax()]; last = s3[s3.epoch == s3.epoch.max()]
    print(f"   {n:14s} best34 {b4.g.mean():+.4f} ({(b4.g > 0).sum()}/{len(b4)}) | e8 {last.g.mean():+.4f} | dacc_e8 {(last.acc - last.acc_v5).mean():+.4f} | corr(ĉ,c) e8 {last.corr_c.mean():.3f}")
EOF
for N in $NAMES; do
  P=ADV_h_${N}_$SV
  step "[$N] predict nút top1 + T134 + val"
  python -u "$SRC/stage2/t156_advisor.py" predict --save $SV --tag adv_h_$N --name $P 2>&1 | grep -a -E "cập nhật|Error|Traceback" || exit 1
  python -u "$SRC/stage3/t134_objectness.py" --pred $P --tier66 2>&1 | grep -a -E "Error|Traceback"
  [ -f "$W/stage4/pred_${P}_objg.csv" ] || { echo "!! T134 lỗi"; exit 1; }
  V6_PRED=$P T150_PREFIX=t156i_$N python -u "$SRC/experiments/t149_v6_conf.py" --write v6:pow1:1.25:1:1:8 v6objg:pow1:1.25:0.5:1:8 v6:maxnorm:1.25:1:1:8 v6objg:maxnorm:1.25:0.5:1:8 2>&1 | grep -a -E "^->|Error|Traceback" | sed 's/^/   /'
done
echo "   MỐC val (nút top1) — pow1 | pow1+T134 | maxnorm | maxnorm+T134:"
echo "     T156h r_vk      .2225 | .2313 | .2156 | .2221"
echo "     T156h mrel_r_vk .2235 | .2327 | .2156 | .2221"
echo "     v6 LightGBM     .2378 | .2465 | .2282 | .2343 (final của bản cuối = 0.20663)"
step "DONE t156i"
