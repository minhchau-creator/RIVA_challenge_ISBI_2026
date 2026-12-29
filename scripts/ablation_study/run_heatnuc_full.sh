#!/bin/bash
# HN-P · DỰNG LẠI PIPELINE TRÊN NÚT CỦA DETECTOR TỰ TRAIN (HN-1 hoặc HN-2 PWOOD, t127) cho MỌI split (cả train -> head cây học đúng phân bố nút, khác Co-DETR bản gọn).
# Phân loại giữ nguyên v5 (checkpoint ms_bg, qua symlink ms_bg${X}) -> t76 dump -> v6 (t90 head cây) -> hậu xử lý v6 / v8.
# CỔNG: chỉ chạy nếu AP không phân lớp (val sạch, t113) của heatnuc_cnb >= RT-DETR + MARGIN (mặc định .005). Ép chạy: FORCE=1.
# GPU ~3–5 giờ (bước 4–5: v5 predict 5 fold val/test + OOF train), CPU còn lại ~30 phút.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_heatnuc_full.sh > logs/heatnuc_full.log 2>&1 &
DET=${DET:-heatnuc_cnb}; X=${X:-H}   # detector (raw_<DET>.csv) + hậu tố checkpoint / pred (HN-1: H; PWOOD: DET=heatnuc_pw X=P)
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; source "$REPO/configs/riva_env.sh"; S="$REPO/src"; L="$REPO/logs"; mkdir -p "$L"; W="$RIVA3_WORK"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${RIVA_CONDA_ENV:-riva}"; cd "$REPO"; source "$REPO/configs/riva_env.sh"
set -e
[ -f $W/raw_$DET.csv ] || { echo "LỖI: chưa có raw_$DET.csv (chạy HN-1 trước)"; exit 1; }
echo "=== 0/8 cổng t113: HN-1 vs RT-DETR (val sạch) $(date +%T)"
python -u $S/ablation_study/t113_det_compare.py --raws rtdetr_x_nbs16 $DET 2>&1 | grep -a -v -i -E "warn|pytree" | tee $L/gate_$DET.log
R=$(grep -a "\[t113\] rtdetr_x_nbs16:" $L/gate_$DET.log | sed -E 's/.*lớp ([0-9.]+).*/\1/'); H=$(grep -a "\[t113\] $DET:" $L/gate_$DET.log | sed -E 's/.*lớp ([0-9.]+).*/\1/')
echo "   AP không phân lớp: RT-DETR $R | HN-1 $H | ngưỡng +${MARGIN:-0.005}"
if [ -z "$FORCE" ] && ! python -c "import sys; sys.exit(0 if float('$H') >= float('$R') + float('${MARGIN:-0.005}') else 1)"; then
  echo "HN-1 KHÔNG hơn RT-DETR đủ ngưỡng -> DỪNG (ép chạy: FORCE=1)"; echo "=== DONE (dừng ở cổng) $(date +%T)"; exit 0
fi
echo "=== 1/8 điểm -> cells_$DET.csv $(date +%T)"
python - <<PY
import pandas as pd
d = pd.read_csv("$W/raw_$DET.csv").rename(columns={"score": "det_score"})
d = d.sort_values(["image_filename", "det_score"], ascending=[True, False]).groupby("image_filename").head(500)
d.to_csv("$W/cells_$DET.csv", index=False, float_format="%.6f"); print(f"{d.image_filename.nunique()} ảnh, {len(d)} điểm ({len(d) / d.image_filename.nunique():.0f}/ảnh)")
PY
echo "=== 2/8 nút (t18) $(date +%T)"
python -u $S/t18_match_nodes.py --cells cells_$DET.csv --out nodes_$DET.csv 2>&1 | tail -n 12
ln -sfn $W/ms_bg $W/ms_bg${X}
for f in 0 1 2 3 4; do
  if [ -f $W/stage4/pred_MS_bg${X}_f$f.csv ]; then echo "=== 3/8 fold $f đã có -> bỏ qua"; continue; fi
  echo "=== 3/8 v5 predict fold $f trên nút HN-1 (val + test) $(date +%T)"
  python -u $S/t62_mslora.py --save ms_bg${X} --nodes nodes_$DET.csv --predict --pred_name MS_bg${X}_f$f --splits val test --folds $f 2>&1 | grep -a --line-buffered -E "nút|Error|Traceback"
done
python -u $S/ablation_study/t123_avg_folds.py --name MS_bg${X}
if [ ! -f $W/stage4/pred_MS_bg${X}_oofall.csv ]; then
  echo "=== 4/8 v5 OOF trên ảnh train (mỗi ảnh dự đoán bằng fold chưa thấy nó) $(date +%T)"
  python -u $S/t62_mslora.py --save ms_bg${X} --nodes nodes_$DET.csv --predict --oof --oof_all --pred_name MS_bg${X}_oofall --splits train 2>&1 | grep -a --line-buffered -E "nút|--oof|Error|Traceback"
else
  echo "=== 4/8 đã có pred_MS_bg${X}_oofall.csv -> bỏ qua"
fi
echo "=== 5/8 t76 dump (train + val + test đều là nút HN-1) $(date +%T)"
python -u $S/t76_gnn_context.py dump --save ms_bg${X} --oof MS_bg${X}_oofall --base MS_bg${X} 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a --line-buffered -v -E "it/s|s/it|warn" | tail -n 12
echo "=== 6/8 t90 head cây v6 $(date +%T)"
python -u $S/ablation_study/t90_group_tree.py --save ms_bg${X} --oof MS_bg${X}_oofall --base MS_bg${X} --base_fold "MS_bg${X}_f{f}" --cfg flat_allR --suffix _cw0 --write 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a --line-buffered -E "^==|^v5:|Error|Traceback"
set +e
echo "=== 7/8 t51 (val SẠCH) $(date +%T)"
python -u $S/t51_submit.py --preds MS_bg${X}_t90_flat_allR_cw0 --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out t51_${DET}_v6 2>&1 | grep -a -E "mAP [0-9]|final:"
python -u $S/t51_submit.py --preds MS_bg${X}_t90_flat_allR_cw0 --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 20 --gamma 1 --la_tau 1 --alpha_cls ENDO:0.5 INFL:0.5 LSIL:0.75 NILM:0.75 --gamma_cls HSIL ASCH --gamma_c 2.5 --out t51_${DET}_v8 2>&1 | grep -a -E "mAP [0-9]|final:"
echo "=== 8/8 AP từng lớp: v8 RT-DETR (t51_m3_all, val .2287) vs HN-1 v6 / v8 vs Co-DETR (t51_cdetr_v6, val thổi phồng) $(date +%T)"
python -u $S/ablation_study/t92_class_ap.py t51_m3_all t51_${DET}_v6 t51_${DET}_v8 t51_cdetr_v6 2>&1 | grep -v -i -E "warn|pytree"
echo "   file nộp: outputs/pipeline_3/t51_${DET}_v6/results_final.csv , outputs/pipeline_3/t51_${DET}_v8/results_final.csv"
echo "=== DONE HN-P $(date +%T)"
