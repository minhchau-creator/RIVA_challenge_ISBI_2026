#!/bin/bash
# T133 hiệu chỉnh nhiệt độ theo fold trước head v6, cho nền gốc và SupCon (CPU, ~20 phút). So với an_supcon_gap (cùng LightGBM seed 0, bag 0.9):
#   gốc flat_v5 .2175 / flat_allR .2363 ; SupCon flat_v5 .2051 / flat_allR .2336
#   nohup bash scripts/ablation_study/run_t133.sh > logs/t133.log 2>&1 &
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"
export PYTHONPATH="$SRC:$SRC/stages:$SRC/codetr:$SRC/ablation_study${PYTHONPATH:+:$PYTHONPATH}"
for nb in "goc ms_bgC MS_bg_oofall MS_bgC" "supcon ms_bgSSC MS_BGSS_oofall MS_BGSSC"; do
  set -- $nb
  for mode in ent nll; do
    echo "== [$1 $mode] hiệu chỉnh T theo fold   $(date +%H:%M)"
    python -u "$SRC/ablation_study/t133_fold_temp.py" --save $2 --base $4 --oof $3 --mode $mode || { echo "!! t133 lỗi"; continue; }
    echo "== [$1 $mode] head LightGBM seed 0"
    python -u "$SRC/ablation_study/t90_group_tree.py" --save $2 --oof ${3}_T$mode --base ${4}_T$mode --base_fold "${4}_T${mode}_f{f}" --cfg flat_v5 flat_allR --engine lgbm --seed_i 0 --bag 0.9 --suffix _t133_${1}_$mode 2>&1 \
      | grep --line-buffered -a -E "^v5: CV|^== flat|Error|Traceback"
  done
done
echo "== TỔNG HỢP CV mAP tuyệt đối (raw = an_supcon_gap)"
python - <<'EOF'
import pandas as pd
from config import OUT
R = OUT / "t90_group_tree"; rows = []
for nb in ("goc", "supcon"):
    for tag, f in (("raw", f"results_gap_{nb}.csv"), ("Tent", f"results_t133_{nb}_ent.csv"), ("Tnll", f"results_t133_{nb}_nll.csv")):
        if (R / f).exists():
            r = pd.read_csv(R / f).set_index("cfg")
            rows.append(dict(nen=nb, hieu_chinh=tag, cv_v5=r.cv_map.get("v5"), cv_flat_v5=r.cv_map.get("flat_v5"), cv_flat_allR=r.cv_map.get("flat_allR"),
                             val_v5=r.val_map.get("v5"), val_flat_allR=r.val_map.get("flat_allR")))
print(pd.DataFrame(rows).round(4).to_string(index=False))
EOF
echo "=== DONE t133 $(date +%H:%M)"
