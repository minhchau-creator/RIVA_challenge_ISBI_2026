#!/bin/bash
# Điểm 'được gán nhãn' q từ nhân CellposeSAM, nhân vào conf (plab *= q^δ). CPU ~15-25 phút (gồm stage 0 nếu chưa có nuclei.csv). Chạy từ gốc repo.
# Chọn δ trên val SẠCH (detector tự train RT-DETR, hậu xử lý v8); Co-DETR val bị thổi phồng (chỉ xem). File nộp Co-DETR cho từng δ.
source "$(dirname "$0")/../_common.sh"; set -e -o pipefail
[ -f "$RIVA3_WORK/nuclei.csv" ] || bash "$REPO/scripts/stage0_prepare.sh"
python -u "$SRC/experiments/an_labeled_q.py" 2>&1 | grep --line-buffered -a -v -i warn
for d in 0 0.25 0.5 1 2; do
  sfx=$([ "$d" = 0 ] && echo "" || echo "_q$d")
  python -u "$SRC/stage3/t51_submit.py" --preds MS_bg_t90_flat_allR_cw0$sfx --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 20 --gamma 1 --la_tau 1 \
    --alpha_cls ENDO:0.5 INFL:0.5 LSIL:0.75 NILM:0.75 --gamma_cls HSIL ASCH --gamma_c 2.5 --out q_own_$d 2>&1 | grep --line-buffered -a "mAP [0-9]" | sed "s/^/[RT-DETR val SẠCH δ=$d] /"
  python -u "$SRC/stage3/t51_submit.py" --preds MS_bgC_t90_flat_allR_cw0$sfx --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out q_cdetr_$d 2>&1 | grep --line-buffered -a "mAP [0-9]" | sed "s/^/[Co-DETR val (thổi phồng) δ=$d] /"
  cp "$RIVA3_OUT/q_cdetr_$d/results_final.csv" "/kaggle/working/submission_q$d.csv" 2>/dev/null || true
done
echo "=== DONE (mốc δ=0: RT-DETR val .2287, Co-DETR val .2606)"
