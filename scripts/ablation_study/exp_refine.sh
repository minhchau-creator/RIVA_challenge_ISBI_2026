#!/bin/bash
# v9 refine: hiệu chỉnh theo dịch chuyển nhãn TỪNG ẢNH trên v6 (HGB flat_allR), chấm bằng CV mAP có det (5 fold slide) + t51.
#   em:λ   = EM prior adaptation (Saerens 2002), λ hệ số co      dart:N = module kiểu DART (g(s_ảnh) -> độ lệch logit), N ảnh giả Dirichlet
# Cổng nộp: ΔCV >= +0.01 VÀ 5/5 fold dương (final dao động ~±0.008).
# Chạy từ repo sau khi kích hoạt env:  bash scripts/ablation_study/exp_refine.sh 2>&1 | tee logs/refine.log
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"
export PYTHONPATH="$SRC:$SRC/stages:$SRC/codetr:$SRC/ablation_study${PYTHONPATH:+:$PYTHONPATH}"
R=${R:-"em:0.25 em:0.5 em:1 dart:0 dart:2000"}
echo "== t90 flat_allR + --refine $R   $(date +%H:%M)"
python -u "$SRC/ablation_study/t90_group_tree.py" --save ms_bgC --oof MS_bg_oofall --base MS_bgC --base_fold "MS_bgC_f{f}" --cfg flat_allR --suffix _ref --refine $R --write 2>&1 \
  | grep --line-buffered -a -v -i warn | grep --line-buffered -a -v -E "CV fold|-> .*pred_"
for sp in $R; do
  p="MS_bgC_t90_flat_allR_ref_$(echo $sp | tr -d ':' | tr '.' 'p')_ref"; echo "-- t51 $p"
  python -u "$SRC/t51_submit.py" --preds $p --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out v9_$p 2>&1 | grep -a -E "mAP [0-9]|^-> /"
done
echo "=== DONE"
