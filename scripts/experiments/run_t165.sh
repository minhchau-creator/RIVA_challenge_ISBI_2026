#!/bin/bash
# T165 — 3 phép kiểm tra RẺ trước khi train LoRA đầu-cuối (bản gọn: NuClick + R/A, bỏ CellposeSAM).
#   (a) trần oracle của phép ghép T160 trên val                                    [CPU, vài phút]
#   (b) A tính từ nhân NuClick tại các nút (± lọc bằng Confidence trước) so với A từ CellposeSAM,
#       trên head của thầy z cố định (cấu hình r_vk của T156h): CV 5 fold theo slide + val T160 w 0.2   [GPU nhẹ ~30–60 phút]
#   (c) tập điểm Co-DETR trên ảnh train (in-sample) so với val / final           [CPU, ~10–20 phút]
#   Chạy SAU khi run_t162.sh xong (dùng chung GPU; zv_vk của T162 được dùng làm mốc "không A" nếu đã có).
#   nohup bash scripts/experiments/run_t165.sh > logs/t165.log 2>&1 &
source "$(dirname "$0")/../_common.sh"; set -o pipefail
SV=${SV:-ms_bgT1}; PAR=${PAR:-2}
COMMON="--fuse concat --img_ctx --cls_only --v5_in --kl 1 --branches r"
declare -A CFG=([r_vk_anc]="--a_src nuclick" [r_vk_ancc]="--a_src nuclick_conf")
NEW="r_vk_anc r_vk_ancc"
mkdir -p "$REPO/logs/t165"

step "[a] trần oracle T160 (val)"
python -u "$SRC/experiments/t165_checks.py" oracle 2>&1 | grep --line-buffered -a -v "^ *$" || exit 1

step "[c] tập điểm Co-DETR: train (in-sample) vs val / final"
python -u "$SRC/experiments/t165_checks.py" points 2>&1 | grep --line-buffered -a -v "^ *$" || exit 1

step "[b1] train head r_vk với A từ NuClick; log: $REPO/logs/t165/<tên>.log"
n=0
for N in $NEW; do
  if [ -f "$W/t76/$SV/adv_h_$N/fold4.pt" ]; then echo "   [$N] đã có, bỏ qua"; continue; fi
  ( python -u "$SRC/stage2/t156_advisor.py" train --save $SV --tag adv_h_$N $COMMON ${CFG[$N]} > "$REPO/logs/t165/$N.log" 2>&1
    echo "   xong [$N] $(date +%T) | $(grep -a 'T165' "$REPO/logs/t165/$N.log" | head -1)" ) &
  n=$((n + 1)); [ $((n % PAR)) -eq 0 ] && wait
done
wait
for N in $NEW; do [ -f "$W/t76/$SV/adv_h_$N/fold4.pt" ] || { echo "!! [$N] lỗi:"; grep -a -E "Error|Traceback" -A4 "$REPO/logs/t165/$N.log" | head -10; exit 1; }; done

step "[b2] CV 5 fold theo slide (mAP 'chỉ lớp' − v5)"
python - "r_vk zv_vk $NEW" <<'EOF'
import sys
import pandas as pd
from t76_gnn_context import RES
rows = []
for n in sys.argv[1].split():
    f = RES / f"adv_h_{n}_history.csv"
    if not f.exists():
        print(f"   ({n}: chưa có, bỏ qua)"); continue
    h = pd.read_csv(f); h["g"] = h.map_cls - h.map_v5; s3, s4 = h[h.stage.astype(str) == "3"], h[h.stage.astype(str) == "4"]
    b4 = s4.loc[s4.groupby("fold").g.idxmax()] if len(s4) else s3.loc[s3.groupby("fold").g.idxmax()]
    rows.append(dict(cauhinh=n, best34=b4.g.mean(), thang=f"{(b4.g > 0).sum()}/{len(b4)}", fold=" ".join(f"{v:+.4f}" for v in b4.sort_values("fold").g)))
t = pd.DataFrame(rows); print(t.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
b = t.set_index("cauhinh").best34
for x, y, lab in (("r_vk_anc", "r_vk", "A NuClick − A CellposeSAM"), ("r_vk_ancc", "r_vk", "A NuClick lọc Confidence − A CellposeSAM"),
                  ("r_vk", "zv_vk", "A CellposeSAM − không A"), ("r_vk_anc", "zv_vk", "A NuClick − không A"), ("r_vk_ancc", "zv_vk", "A NuClick lọc Conf − không A")):
    if x in b and y in b:
        print(f"   {lab:42s}: {b[x] - b[y]:+.4f}")
EOF

step "[b3] predict nút top1 + val T160 (w 0.2), bootstrap theo slide so với r_vk (A CellposeSAM)"
SRCARG="r_vk=ADV_h_r_vk_$SV"
[ -f "$W/stage4/pred_ADV_h_zv_vk_$SV.csv" ] && SRCARG="$SRCARG zv_vk=ADV_h_zv_vk_$SV"
for N in $NEW; do
  P=ADV_h_${N}_$SV
  python -u "$SRC/stage2/t156_advisor.py" predict --save $SV --tag adv_h_$N --name $P 2>&1 | grep --line-buffered -a -E "fold [0-9]:|Error|Traceback" | sed -u "s/^/   [$N] /" || exit 1
  SRCARG="$SRCARG $N=$P"
done
python -u "$SRC/experiments/t160_fuse.py" --src $SRCARG --w_fixed 0.2 --ref r_vk --nboot 200 2>&1 | grep --line-buffered -a -v "^ *->"
echo "Đọc (b): bỏ CellposeSAM an toàn nếu A NuClick (thường hoặc lọc Confidence) ≈ A CellposeSAM trên CV (chênh ≥ −.002) VÀ val (không thua ở > 70 % lần bootstrap)."
step "DONE t165"
