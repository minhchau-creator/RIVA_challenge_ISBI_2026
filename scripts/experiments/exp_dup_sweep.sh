#!/bin/bash
# Phân tích an_bg_top: âm tính nhiều nhất = detection TRÙNG quanh GT đã ghép (+.094 AP oracle). Thử gộp / bỏ trùng mạnh hơn ở STAGE 3 (không train lại).
# Lưới: --merge_px (gộp KHÔNG phân lớp, trộn xác suất) 16 20 24 30 × --dedup (bỏ trùng CÙNG LỚP, giữ dòng conf cao) 8 16 24 32. CPU ~15-25 phút.
#   A · detector tự train (RT-DETR, hậu xử lý v8) -> val SẠCH, dùng để CHỌN.   B · Co-DETR (hậu xử lý v6) -> val bị thổi phồng, chỉ xem hướng.
# Hiện tại: A = merge 20 / dedup 8, B = merge 16 / dedup 8. Chạy từ gốc repo:  bash scripts/experiments/exp_dup_sweep.sh
source "$(dirname "$0")/../_common.sh"; set -e
G="--merge_px 16 20 24 30 --dedup 8 16 24 32"
show() { python - "$RIVA3_OUT/$1/sweep.csv" "$2" <<'PY'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1]); m, dd = map(float, sys.argv[2].split("/")); b = d[(d.merge_px == m) & (d.dedup == dd)]["map"].iloc[0]
d["Δ_vs_hien_tai"] = d["map"] - b
print(d.pivot(index="merge_px", columns="dedup", values="map").round(4).to_string()); print(f"hiện tại merge {m:g} / dedup {dd:g} = {b:.4f}")
print(d.sort_values("map", ascending=False)[["merge_px", "dedup", "map", "map_50", "map_75", "Δ_vs_hien_tai"]].head(5).round(4).to_string(index=False))
PY
}
if [ -f "$RIVA3_WORK/stage4/pred_MS_bg_t90_flat_allR_cw0.csv" ]; then
  step "A · detector tự train, val sạch"
  python -u "$SRC/stage3/t51_submit.py" --preds MS_bg_t90_flat_allR_cw0 --topk 8 --alpha 1.25 --box 100 --gamma 1 --la_tau 1 \
    --alpha_cls ENDO:0.5 INFL:0.5 LSIL:0.75 NILM:0.75 --gamma_cls HSIL ASCH --gamma_c 2.5 $G --out sweep_dup_own 2>&1 | grep -a "mAP"
  show sweep_dup_own 20/8
else
  echo "[A] thiếu stage4/pred_MS_bg_t90_flat_allR_cw0.csv -> bỏ qua A"
fi
step "B · Co-DETR (val thổi phồng)"
python -u "$SRC/stage3/t51_submit.py" --preds MS_bgC_t90_flat_allR_cw0 --topk 8 --alpha 1.25 --box 100 --gamma 1 --la_tau 1 $G --out sweep_dup_codetr 2>&1 | grep -a "mAP"
show sweep_dup_codetr 16/8
step "DONE"
