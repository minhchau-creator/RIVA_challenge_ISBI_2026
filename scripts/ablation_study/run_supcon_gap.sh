#!/bin/bash
# Chẩn đoán vì sao SupCon thua sau head (CPU, ~20–25 phút). Chạy từ repo sau khi kích hoạt env:
#   nohup bash scripts/ablation_study/run_supcon_gap.sh > logs/supcon_gap.log 2>&1 &
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"
export PYTHONPATH="$SRC:$SRC/stages:$SRC/codetr:$SRC/ablation_study${PYTHONPATH:+:$PYTHONPATH}"
echo "== [1/3] A+B: đồng nhất giữa model fold + OOF từng fold   $(date +%H:%M)"
python -u "$SRC/ablation_study/an_supcon_gap.py" || echo "!! an_supcon_gap lỗi"
CFGS="flat_v5 flat_vz flat_vzA flat_all flat_allR"
for nb in "goc ms_bgC MS_bg_oofall MS_bgC" "supcon ms_bgSSC MS_BGSS_oofall MS_BGSSC"; do
  set -- $nb
  echo "== [C] bỏ dần nhóm đặc trưng, nền $1, LightGBM seed 0   $(date +%H:%M)"
  python -u "$SRC/ablation_study/t90_group_tree.py" --save $2 --oof $3 --base $4 --base_fold "${4}_f{f}" --cfg $CFGS --engine lgbm --seed_i 0 --bag 0.9 --suffix _gap_$1 2>&1 \
    | grep --line-buffered -a -E "^v5: CV|^== flat|Error|Traceback"
done
echo "== [C] TỔNG HỢP: CV mAP tuyệt đối theo nhóm đặc trưng (supcon − gốc)"
python - <<'EOF'
import pandas as pd
from config import OUT
r = {n: pd.read_csv(OUT / "t90_group_tree" / f"results_gap_{n}.csv").set_index("cfg") for n in ("goc", "supcon")}
T = pd.DataFrame({"cv_goc": r["goc"].cv_map, "cv_supcon": r["supcon"].cv_map, "val_goc": r["goc"].val_map, "val_supcon": r["supcon"].val_map})
T["cv_ss-goc"] = T.cv_supcon - T.cv_goc; T["val_ss-goc"] = T.val_supcon - T.val_goc
print(T.round(4).to_string())
EOF
echo "=== DONE supcon_gap $(date +%H:%M)"
