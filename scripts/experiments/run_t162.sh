#!/bin/bash
# T162 — HÌNH THÁI CÓ ĐÓNG GÓP VÀO KẾT QUẢ T160 KHÔNG? (ablation có kiểm soát, không nộp final)
#   T160 ablation final: r_vk 0.22104 ≈ mrel_r_vk 0.22071 ≈ v5 trơn 0.22046 (nhiễu final ±.008 -> không tách được).
#   -> đo trên 2 thước đo có nhiều dữ liệu hơn: (1) CV 5 fold theo SLIDE trên 100 slide train ("chỉ lớp", như T156h),
#      (2) val T160 ở CÙNG w = 0.2, bootstrap theo slide so với head KHÔNG hình thái (op_vk).
#   Mọi head: --fuse concat --img_ctx --cls_only --v5_in --kl 1 (như mrel_r_vk đã nộp). Chỉ đổi nhánh:
#     op_vk      : không nhánh nào  = chỉ ý kiến v5 + hiệu chỉnh (đối chứng KHÔNG hình thái, KHÔNG z)
#     a_vk       : r chỉ phần a     = hình thái / mật độ nhân CellposeSAM so với ảnh (A của v6, 5 cột)
#     mrel_vk    : m (so trong ảnh) = Tier66 + NuClick so với ảnh, qua cổng Confidence (khối của thầy)
#     mrel_a_vk  : m + a            = TOÀN BỘ hình thái, không UNI2-h z
#     zv_vk      : r phần z, v      = UNI2-h z − TB ảnh + log p v5 − TB ảnh, KHÔNG hình thái
#     r_vk, mrel_r_vk               = đã có từ T156h (tự train lại nếu thiếu)
#   nohup bash scripts/experiments/run_t162.sh > logs/t162.log 2>&1 &
source "$(dirname "$0")/../_common.sh"; set -o pipefail
SV=${SV:-ms_bgT1}; PAR=${PAR:-3}
COMMON="--fuse concat --img_ctx --cls_only --v5_in --kl 1"
declare -A CFG=(
  [op_vk]="--branches ''"
  [a_vk]="--branches r --r_parts a"
  [mrel_vk]="--branches m --m_rel"
  [mrel_a_vk]="--branches mr --m_rel --r_parts a"
  [zv_vk]="--branches r --r_parts zv"
  [r_vk]="--branches r"
  [mrel_r_vk]="--branches mr --m_rel"
)
NAMES=${NAMES:-"op_vk a_vk mrel_vk mrel_a_vk zv_vk r_vk mrel_r_vk"}
mkdir -p "$REPO/logs/t162"

step "[1/4 train] head còn thiếu, $PAR song song; log: $REPO/logs/t162/<tên>.log (xem: tail -f $REPO/logs/t162/a_vk.log)"
n=0
for N in $NAMES; do
  if [ -f "$W/t76/$SV/adv_h_$N/fold4.pt" ]; then echo "   [$N] đã có checkpoint, bỏ qua train"; continue; fi
  ( eval python -u "$SRC/stage2/t156_advisor.py" train --save $SV --tag adv_h_$N $COMMON ${CFG[$N]} > "$REPO/logs/t162/$N.log" 2>&1
    echo "   xong train [$N] $(date +%T)" ) &
  n=$((n + 1)); [ $((n % PAR)) -eq 0 ] && wait
done
wait
for N in $NAMES; do [ -f "$W/t76/$SV/adv_h_$N/fold4.pt" ] || { echo "!! [$N] thiếu checkpoint:"; grep -a -E "Error|Traceback" -A3 "$REPO/logs/t162/$N.log" | head -8; exit 1; }; done

step "[2/4 CV] 5 fold theo slide trên train, mAP 'chỉ lớp' − v5 (mốc v6 LightGBM +.0128)"
python - "$NAMES" <<'EOF'
import sys
import pandas as pd
from t76_gnn_context import RES
rows = []
for n in sys.argv[1].split():
    h = pd.read_csv(RES / f"adv_h_{n}_history.csv"); h["g"] = h.map_cls - h.map_v5
    s3, s4 = h[h.stage.astype(str) == "3"], h[h.stage.astype(str) == "4"]
    b4 = s4.loc[s4.groupby("fold").g.idxmax()] if len(s4) else s3.loc[s3.groupby("fold").g.idxmax()]
    e8 = s3[s3.epoch == s3.epoch.max()]
    rows.append(dict(cauhinh=n, best34=b4.g.mean(), sd_fold=b4.g.std(), thang=f"{(b4.g > 0).sum()}/{len(b4)}", e8=e8.g.mean(),
                     dacc=(e8.acc - e8.acc_v5).mean(), dF1=(e8.f1 - e8.f1_v5).mean()))
t = pd.DataFrame(rows); pd.set_option("display.width", 200)
print(t.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
b = t.set_index("cauhinh").best34
for x, y, lab in (("a_vk", "op_vk", "hình thái CellposeSAM (A)"), ("mrel_vk", "op_vk", "Tier66/NuClick qua cổng"), ("mrel_a_vk", "op_vk", "toàn bộ hình thái"),
                  ("r_vk", "zv_vk", "A khi đã có z, v"), ("mrel_r_vk", "r_vk", "Tier66/NuClick khi đã có z, v, A")):
    if x in b and y in b:
        print(f"   đóng góp {lab:34s}: {x} − {y} = {b[x] - b[y]:+.4f}")
EOF

step "[3/4 predict] nút top1 val/test (TB 5 head fold)"
SRCARG="v5=MS_bgT1"
for N in $NAMES; do
  P=ADV_h_${N}_$SV
  if [ -f "$W/stage4/pred_$P.csv" ] && [ "$W/stage4/pred_$P.csv" -nt "$W/t76/$SV/adv_h_$N/fold4.pt" ]; then echo "   [$N] đã có pred"; else
    python -u "$SRC/stage2/t156_advisor.py" predict --save $SV --tag adv_h_$N --name $P 2>&1 | grep --line-buffered -a -E "fold [0-9]:|cập nhật|Error|Traceback" | sed -u "s/^/   [$N] /" || exit 1
  fi
  SRCARG="$SRCARG $N=$P"
done

step "[4/4 val T160] w = 0.2 cho MỌI nguồn, bootstrap theo slide so với op_vk (không hình thái) và với D"
python -u "$SRC/experiments/t160_fuse.py" --src $SRCARG --w_fixed 0.2 --ref op_vk --nboot 200 2>&1 | grep --line-buffered -a -v "^ *->"
echo "Đọc: hình thái có đóng góp nếu (a) CV: a_vk / mrel_vk / mrel_a_vk > op_vk rõ (≥ +.003, ≥ 4/5 fold) VÀ (b) val: hơn op_vk ở ≥ 80 % lần bootstrap."
step "DONE t162"
