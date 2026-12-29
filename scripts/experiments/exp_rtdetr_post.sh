#!/bin/bash
# Hậu xử lý kiểu bạn (MeanHead + Objectness) trên RT-DETR tự train; học trên val (CV theo slide) -> mAP val SẠCH + file nộp. CPU ~20-30 phút.
# Mốc: pipeline tự làm (hậu xử lý v8) val .2287, final 0.17762. Chạy từ gốc repo:  bash scripts/experiments/exp_rtdetr_post.sh
source "$(dirname "$0")/../_common.sh"; set -e -o pipefail
[ -f "$RIVA3_WORK/nuclei.csv" ] || bash "$REPO/scripts/stage0_prepare.sh"
python -u "$SRC/experiments/exp_rtdetr_post.py" 2>&1 | grep --line-buffered -a -v -i warn
for v in "" _pq _pmc _pmg _pqmc; do
  python -u "$SRC/stage3/t51_submit.py" --preds MS_bg_t90_flat_allR_cw0$v --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 20 --gamma 1 --la_tau 1 \
    --alpha_cls ENDO:0.5 INFL:0.5 LSIL:0.75 NILM:0.75 --gamma_cls HSIL ASCH --gamma_c 2.5 --out post$v 2>&1 | grep --line-buffered -a "mAP [0-9]" | sed "s/^/[val SẠCH ${v:-gốc}] /"
  [ -n "$v" ] && cp "$RIVA3_OUT/post$v/results_final.csv" "/kaggle/working/submission_rtdetr_post$v.csv"
done
echo "=== DONE (mốc: val .2287, final 0.17762)"
