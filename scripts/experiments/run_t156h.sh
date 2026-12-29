#!/bin/bash
# T156h — head của thầy CHỈ với đầu vào tương đối + ý kiến v5 + phạt KL (sau T156g: z tuyệt đối làm head học thuộc).
#   Mọi cấu hình: --fuse concat --img_ctx --cls_only (head chỉ đổi p(c | tb), plab giữ v5 — cùng vai trò v6).
#   Mốc cần đuổi: v6 LightGBM flat_allR trên CÙNG thước đo CV = +.0128 (4/5 fold). Head thầy tốt nhất T156g: none +.0026, r +.0017.
#   Chỉ train + CV (không predict / val). 4 cấu hình song song mỗi đợt (~27 phút / đợt).
#   nohup bash scripts/experiments/run_t156h.sh > logs/t156h.log 2>&1 &
source "$(dirname "$0")/../_common.sh"; set -o pipefail
SV=${SV:-ms_bgT1}; PAR=${PAR:-4}
declare -A CFG=(
  [none_v]="--branches '' --v5_in"
  [r_v]="--branches r --v5_in"
  [r_vk]="--branches r --v5_in --kl 1"
  [mrel_r]="--branches mr --m_rel"
  [mrel_r_v]="--branches mr --m_rel --v5_in"
  [mrel_r_vk]="--branches mr --m_rel --v5_in --kl 1"
  [mrel_r_vkc]="--branches mr --m_rel --v5_in --kl 1 --conf_pre 4"
  [zmrel_r_vk]="--branches zmr --m_rel --v5_in --kl 1"
)
NAMES=${NAMES:-"none_v r_v r_vk mrel_r mrel_r_v mrel_r_vk mrel_r_vkc zmrel_r_vk"}
mkdir -p "$REPO/logs/t156h"
run_one() {
  local N=$1
  eval python -u "$SRC/stage2/t156_advisor.py" train --save $SV --tag adv_h_$N --fuse concat --img_ctx --cls_only ${CFG[$N]} > "$REPO/logs/t156h/$N.log" 2>&1
  echo "   xong [$N] $(date +%T) ($(grep -a -c 'epoch' "$REPO/logs/t156h/$N.log") dòng epoch)"
}
step "[train] ${NAMES} — $PAR cấu hình song song; log từng cấu hình: $REPO/logs/t156h/<tên>.log (xem: tail -f $REPO/logs/t156h/mrel_r_vk.log)"
n=0
for N in $NAMES; do
  run_one $N & n=$((n + 1))
  [ $((n % PAR)) -eq 0 ] && wait
done
wait
for N in $NAMES; do grep -a -q "== adv_h_$N" "$REPO/logs/t156h/$N.log" || { echo "!! [$N] lỗi:"; grep -a -E "Error|Traceback" -A3 "$REPO/logs/t156h/$N.log" | head -8; }; done
step "[tổng hợp] mAP 'chỉ lớp' − v5 (cùng nút giữ lại), trung bình 5 fold | mốc v6 LightGBM = +.0128"
python - "$NAMES" <<'EOF'
import sys
import pandas as pd
from t76_gnn_context import RES
rows = []
for n in sys.argv[1].split():
    try:
        h = pd.read_csv(RES / f"adv_h_{n}_history.csv")
    except FileNotFoundError:
        continue
    h["g"] = h.map_cls - h.map_v5; s3, s4 = h[h.stage.astype(str) == "3"], h[h.stage.astype(str) == "4"]
    e = lambda k: s3[s3.epoch == k].g.mean()
    b3 = s3.loc[s3.groupby("fold").g.idxmax()]; b4 = s4.loc[s4.groupby("fold").g.idxmax()] if len(s4) else b3
    last = s3[s3.epoch == s3.epoch.max()]
    rows.append(dict(cauhinh=n, e1=e(1), e4=e(4), e8=e(8), best3=b3.g.mean(), best3_ep=b3.epoch.mean(), win3=f"{(b3.g > 0).sum()}/{len(b3)}",
                     best34=b4.g.mean(), win34=f"{(b4.g > 0).sum()}/{len(b4)}", pct_v6=b4.g.mean() / 0.0128,
                     dacc_e8=(last.acc - last.acc_v5).mean(), dF1_e8=(last.f1 - last.f1_v5).mean()))
t = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print(t.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
print("e1/e4/e8 = giai đoạn 3 ở epoch đó | best3 = epoch tốt nhất giai đoạn 3 (best3_ep = epoch TB) | best34 = sau giai đoạn 4 (đúng checkpoint sẽ predict)\n"
      "pct_v6 = best34 / .0128 (mốc v6; chọn epoch trên holdout -> best hơi lạc quan, e8 thì không) | dacc/dF1 = head − v5 trên nút có nhãn ở epoch cuối\n"
      "ĐẠT để chạy val: pct_v6 >= 0.8 VÀ e8 > 0 VÀ dacc_e8 >= 0")
EOF
step "DONE t156h"
