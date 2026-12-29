#!/bin/bash
# T159 — ý thầy bản v3: Co-DETR làm GỐC, head chỉ sửa điểm lớp s_c (Δ_c); học trên NÚT Co-DETR ẢNH VAL, 5 fold theo ảnh × 3 seed (hình v3, panel f).
#   Mốc: D (điểm lớp Co-DETR thô trên nút, gộp 16, dedup 8) val .2442 / final 0.20919; Co-DETR nộp thẳng final 0.20934.
#   Bước 0 = chạy thử 1 seed 1 epoch (bắt lỗi sớm, ~vài phút), rồi 6 cấu hình (đủ + 5 ablation), PAR song song.
#   nohup bash scripts/experiments/run_t159.sh > logs/t159.log 2>&1 &
source "$(dirname "$0")/../_common.sh"; set -o pipefail
PAR=${PAR:-3}; mkdir -p "$REPO/logs/t159"
declare -A CFG=(
  [full]=""
  [nosc]="--supcon 0"
  [noz]="--no_z"
  [nom]="--no_m"
  [noctx]="--no_ctx"
  [oponly]="--no_z --no_m --no_ctx"
)
NAMES=${NAMES:-"full nosc noz nom noctx oponly"}
step "[0] chạy thử: 1 seed, 1 epoch (log: $REPO/logs/t159/smoke.log)"
python -u "$SRC/stage2/t159_codetr_refine.py" --tag smoke --seeds 0 --epochs 1 --epochs_adj 1 --eval_every 1 > "$REPO/logs/t159/smoke.log" 2>&1
grep -a -E "^\[t159\]|mốc|ep 1/1|keep:|row :|DONE" "$REPO/logs/t159/smoke.log" | head -20
grep -a -q "DONE t159 smoke" "$REPO/logs/t159/smoke.log" || { echo "!! chạy thử lỗi:"; tail -25 "$REPO/logs/t159/smoke.log"; exit 1; }
run_one() {
  local N=$1
  python -u "$SRC/stage2/t159_codetr_refine.py" --tag $N ${CFG[$N]} > "$REPO/logs/t159/$N.log" 2>&1
  echo "   xong [$N] $(date +%T) | $(grep -a 'row :' "$REPO/logs/t159/$N.log" | sed 's/  */ /g')"
}
step "[1] ${NAMES} — $PAR song song; theo dõi: tail -f $REPO/logs/t159/full.log"
n=0
for N in $NAMES; do
  run_one $N & n=$((n + 1))
  [ $((n % PAR)) -eq 0 ] && wait
done
wait
step "[tổng hợp] OOF val (head học 4/5 ảnh val, đo 1/5) — mốc D_keep / D"
for N in $NAMES; do
  echo "--- $N"
  grep -a -E "^== seed|keep:|row :" "$REPO/logs/t159/$N.log" | sed 's/^/   /' || { echo "   !! lỗi:"; grep -a -E "Error|Traceback" -A3 "$REPO/logs/t159/$N.log" | head -8; }
done
python - "$NAMES" <<'EOF'
import sys
import pandas as pd
from config import OUT
rows = []
for n in sys.argv[1].split():
    try:
        h = pd.read_csv(OUT / f"t159_{n}" / "history.csv")
    except FileNotFoundError:
        continue
    h = h[h.stage.astype(str) == "3"]; last = h[h.epoch == h.epoch.max()]
    curve = h.assign(g=h["map"] - h.map_base).groupby("epoch").g.mean()
    rows.append(dict(cauhinh=n, dmap_fold=(last["map"] - last.map_base).mean(), thang=f"{(last['map'] > last.map_base).sum()}/{len(last)}",
                     dacc=(last.acc - last.acc_base).mean(), dabs=last.dabs.mean(), corr_c=last.corr_c.mean(), cong_nhan=last.gate_lab.mean(), cong_nen=last.gate_bg.mean(),
                     duong_cong=" ".join(f"e{int(k)}:{v:+.4f}" for k, v in curve.items())))
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
print("dmap_fold = mAP phần đo − mốc D_keep cùng phần đo, TB (5 fold × seed), epoch cuối giai đoạn 3 | thang = số (fold, seed) head > mốc\n"
      "dacc = acc 8 lớp nút có nhãn head − Co-DETR | dabs = |Δ| TB | duong_cong = dmap_fold theo epoch (chỉ để xem, không chọn)")
EOF
step "[file nộp final]"
ls -1 "$RIVA3_OUT"/t159_*_{keep,row}/results_final.csv 2>/dev/null | grep -v smoke | sed 's/^/   /'
step "DONE t159"
