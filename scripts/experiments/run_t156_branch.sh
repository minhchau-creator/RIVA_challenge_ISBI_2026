#!/bin/bash
# T156g — NHÁNH NÀO làm khối "Hợp nhất → Δ lớp" học kém? (head của thầy + ngữ cảnh ảnh, --cls_only, fuse concat)
#   8 cấu hình nhánh: z = Linear(z) UNI2-h | m = Linear(Tier66/NuClick + so trong ảnh) qua cổng | r = ngữ cảnh ảnh (R/A)
#   bỏ nhánh = đầu vào nhánh đặt 0. Confidence / cổng / điều chỉnh phân bố giữ nguyên ở mọi cấu hình.
#   Mỗi epoch in thêm: acc / F1 8 lớp trên nút CÓ NHÃN giữ lại, TV đổi lớp trên nút nền / nút có nhãn, mAP "oracle" (head chỉ đổi lớp nút có nhãn thật).
#   Chỉ train + CV (không predict / val). Chạy 4 cấu hình song song mỗi đợt.
#   nohup bash scripts/experiments/run_t156_branch.sh > logs/t156g.log 2>&1 &
source "$(dirname "$0")/../_common.sh"; set -o pipefail
SV=${SV:-ms_bgT1}; PAR=${PAR:-4}; CFGS=${CFGS:-"zmr mr zr zm z m r none"}
mkdir -p "$REPO/logs/t156g"
run_one() {
  local BR=$1; local B=$BR; [ "$BR" = none ] && B=""
  python -u "$SRC/stage2/t156_advisor.py" train --save $SV --tag adv_br_$BR --fuse concat --img_ctx --cls_only --branches "$B" > "$REPO/logs/t156g/$BR.log" 2>&1
  echo "   xong nhánh [$BR] $(date +%T) ($(grep -a -c 'epoch' "$REPO/logs/t156g/$BR.log") dòng epoch)"
}
step "[train] ${CFGS} — $PAR cấu hình song song; log từng cấu hình: $REPO/logs/t156g/<nhánh>.log"
n=0
for BR in $CFGS; do
  run_one $BR & n=$((n + 1))
  [ $((n % PAR)) -eq 0 ] && wait
done
wait
for BR in $CFGS; do grep -a -q "== adv_br_$BR" "$REPO/logs/t156g/$BR.log" || { echo "!! [$BR] lỗi:"; grep -a -E "Error|Traceback" -A3 "$REPO/logs/t156g/$BR.log" | head -8; }; done
step "[tổng hợp] giai đoạn 3, trung bình 5 fold (so với v5 cùng nút)"
python - "$CFGS" <<'EOF'
import sys
import pandas as pd
from t76_gnn_context import RES
rows = []
for br in sys.argv[1].split():
    try:
        h = pd.read_csv(RES / f"adv_br_{br}_history.csv")
    except FileNotFoundError:
        continue
    h = h[h.stage.astype(str) == "3"]
    g = lambda e, c: (h[h.epoch == e][c] - (h[h.epoch == e]["map_v5"] if c.startswith("map") else 0)).mean()
    rows.append(dict(nhanh=br, cls_e1=g(1, "map_cls"), cls_e4=g(4, "map_cls"), cls_e8=g(8, "map_cls"), oracle_e8=g(8, "map_oracle"),
                     dacc_e8=(h[h.epoch == 8].acc - h[h.epoch == 8].acc_v5).mean(), dF1_e8=(h[h.epoch == 8].f1 - h[h.epoch == 8].f1_v5).mean(),
                     tv_nen_e8=h[h.epoch == 8].tv_bg.mean(), tv_nhan_e8=h[h.epoch == 8].tv_lab.mean()))
t = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(t.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
print("cls_e* = mAP 'chỉ lớp' − v5 ở epoch 1/4/8 | oracle_e8 = head chỉ đổi lớp nút có nhãn thật | dacc/dF1 = head − v5 trên nút có nhãn | tv = mức head đổi phân bố lớp (0…1)")
EOF
step "DONE t156g"
