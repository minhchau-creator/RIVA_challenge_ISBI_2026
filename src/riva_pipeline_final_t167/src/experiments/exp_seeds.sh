#!/bin/bash
# So sánh CÔNG BẰNG meta-model (HGB / LightGBM / TabPFN …) bằng nhiều seed: mỗi seed học trên 90% hàng (seed bagging, --bag 0.9),
# báo CV trung bình ± độ lệch chuẩn, val t51 từng seed, rồi trung bình xác suất các seed CÙNG engine (được phép) -> 1 file nộp ổn định / engine.
# Chạy từ repo sau khi kích hoạt env:  ENGINES="hgb lgbm" SEEDS="0 1 2 3 4" bash src/experiments/exp_seeds.sh 2>&1 | tee ~/riva/logs/seeds.log
# TabPFN: cần GPU trống (~3–6 GB) + export TABPFN_TOKEN (read -s); thêm vào ENGINES="tabpfn".
set -o pipefail
# So sánh các mô hình cây (bản cũ v6) bằng nhiều seed; bản cuối không dùng.
SRC="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$SRC:$SRC/stage0:$SRC/stage1:$SRC/stage2:$SRC/stage3${PYTHONPATH:+:$PYTHONPATH}"
ENGINES=${ENGINES:-"hgb lgbm"}; SEEDS=${SEEDS:-"0 1 2 3 4"}; BAG=${BAG:-0.9}; CFG=${CFG:-flat_allR}
SAVE=${SAVE:-ms_bgC}; BASE=${BASE:-MS_bgC}; OOF=${OOF:-MS_bg_oofall}; TAG=${TAG:-}   # nền SupCon: SAVE=ms_bgSSC BASE=MS_BGSSC OOF=MS_BGSS_oofall TAG=SS
T51="--topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"
# Với từng loại mô hình: chạy nhiều seed rồi lấy trung bình.
for e in $ENGINES; do
  case $e in lgbm) python -c "import lightgbm" 2>/dev/null || pip install -q lightgbm;; xgb|edl) python -c "import xgboost" 2>/dev/null || pip install -q xgboost;;
             tabpfn) python -c "import tabpfn" 2>/dev/null || pip install -q tabpfn; [ -z "$TABPFN_TOKEN" ] && echo "!! thiếu TABPFN_TOKEN (read -s TABPFN_TOKEN; export TABPFN_TOKEN)";; esac
  for s in $SEEDS; do
    echo "== $e seed $s   $(date +%H:%M)"
    python -u "$SRC/stage2/t90_group_tree.py" --save $SAVE --oof $OOF --base $BASE --base_fold "${BASE}_f{f}" --cfg $CFG --engine $e --seed_i $s --bag $BAG --suffix _${e}${TAG}_s$s --write 2>&1 \
      | grep --line-buffered -a -E "^== $CFG|Error|Traceback"
    python -u "$SRC/stage3/t51_submit.py" --preds ${BASE}_t90_${CFG}_${e}${TAG}_s$s $T51 --out seeds_${e}${TAG}_s$s 2>&1 | grep -a -E "mAP [0-9]|Error" | sed 's/^.*: mAP/   t51 val mAP/'
  done
  echo "== $e: trung bình xác suất các seed -> pred_${BASE}_t90_${CFG}_${e}${TAG}_mean"
  python - "$e$TAG" "$CFG" "$SEEDS" "$BASE" "$e" "$TAG" <<'EOF'
import sys, numpy as np, pandas as pd
from config import WORK
e, cfg, seeds, base = sys.argv[1], sys.argv[2], sys.argv[3].split(), sys.argv[4]
fs = [WORK / "stage4" / f"pred_{base}_t90_{cfg}_{e}_s{s}.csv" for s in seeds]; fs = [f for f in fs if f.exists()]
d = pd.read_csv(fs[0]); L = [f"logit_{c}" for c in range(8)]; P = np.mean([np.exp(pd.read_csv(f)[L].to_numpy()) for f in fs], 0)
d[L] = np.log(np.clip(P / P.sum(1, keepdims=True), 1e-8, 1)); d.to_csv(WORK / "stage4" / f"pred_{base}_t90_{cfg}_{e}_mean.csv", index=False, float_format="%.5f"); print(f"   {len(fs)} seed")
EOF
  python -u "$SRC/stage3/t51_submit.py" --preds ${BASE}_t90_${CFG}_${e}${TAG}_mean $T51 --out seeds_${e}${TAG}_mean 2>&1 | grep -a -E "mAP [0-9]|^-> /|Error" | sed 's/^.*: mAP/   t51 val mAP/'
done
# In bảng tổng kết.
echo "== TỔNG KẾT"
python - "$ENGINES" "$SEEDS" "$TAG" <<'EOF'
import sys, json, numpy as np, pandas as pd
from config import OUT
rows = []
for e0 in sys.argv[1].split():
    e = e0 + sys.argv[3]; cv, vm = [], []
    for s in sys.argv[2].split():
        f = OUT / "t90_group_tree" / f"results_{e}_s{s}.csv"; b = OUT / f"seeds_{e}_s{s}" / "best.json"
        if f.exists():
            r = pd.read_csv(f); cv.append(float(r[r.cfg != "v5"].cv_gain.iloc[0]))
        if b.exists():
            vm.append(json.load(open(b))["val_map"])
    bm = OUT / f"seeds_{e}_mean" / "best.json"; mean_val = json.load(open(bm))["val_map"] if bm.exists() else np.nan
    rows.append(dict(engine=e, n_seed=len(cv), cv_gain_tb=np.mean(cv), cv_gain_sd=np.std(cv), cv_min=np.min(cv), cv_max=np.max(cv),
                     val_t51_tb=np.mean(vm), val_t51_sd=np.std(vm), val_t51_tb_xs=mean_val))
print(pd.DataFrame(rows).round(4).to_string(index=False))
print("file nộp (trung bình seed):", ", ".join(str(OUT / f"seeds_{e}{sys.argv[3]}_mean" / "results_final.csv") for e in sys.argv[1].split()))
EOF
echo "=== DONE"
