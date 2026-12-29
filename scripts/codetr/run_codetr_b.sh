#!/bin/bash
# GIAI ĐOẠN B (bản gọn): THAY RT-DETR bằng Center-DETR cho ảnh val + test; phân loại vẫn là v5 -> v6 (head cây) -> hậu xử lý.
# Phía train (OOF, z_train) giữ nguyên từ RT-DETR (ms_bg) để không phải chạy Co-DETR trên 828 ảnh train bằng CPU.
# Bước 1 Co-DETR chạy CPU (~1–1.5 giờ cho 69 ảnh final); bước 4–5 dùng GPU (~1–2 giờ). Chạy từ gốc repo:
#   nohup bash scripts/codetr/run_codetr_b.sh > logs/codetr_b.log 2>&1 &
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; source "$REPO/configs/riva_env.sh"; S="$REPO/src"; L="$REPO/logs"; mkdir -p "$L"; W="$RIVA3_WORK"
source "$(conda info --base)/etc/profile.d/conda.sh"
set -e
conda activate "${RIVA_CONDA_ENV:-riva}"; cd "$REPO"; source "$REPO/configs/riva_env.sh"       # riva_env.sh khai báo thư mục ảnh FINAL (thiếu -> images_of('final') rỗng)
python -c "import sys; sys.path.insert(0, 'src'); from config import images_of, image_path; ns = images_of('final'); assert ns, 'images_of(final) rỗng -> kiểm tra riva_env.sh'; open('$L/codetr_imgs_final.txt', 'w').write(''.join(f'final\t{n}\t{image_path(n)}\n' for n in ns)); print(len(ns), 'ảnh final')"
if [ "$(wc -l < $L/codetr_raw_test.csv 2>/dev/null || echo 0)" -le 1 ]; then
  echo "=== 1/7 Center-DETR trên ảnh FINAL (CPU) $(date +%T)"
  conda activate codetr; cd "$CODETR_HOME/Co-DETR"
  python -u $S/codetr/infer_codetr.py --list $L/codetr_imgs_final.txt --out $L/codetr_raw_test.csv --splits final --device ${DEV:-cpu} 2>&1 | grep -a --line-buffered -E "\[codetr\]|->|Error|Traceback"
  [ "$(wc -l < $L/codetr_raw_test.csv)" -gt 1 ] || { echo "LỖI: Co-DETR không ra box nào cho ảnh final -> dừng"; exit 1; }
else
  echo "=== 1/7 đã có codetr_raw_test.csv ($(wc -l < $L/codetr_raw_test.csv) dòng) -> bỏ qua"
fi
conda activate "${RIVA_CONDA_ENV:-riva}"; cd "$REPO"; source "$REPO/configs/riva_env.sh"
echo "=== 2/7 điểm tế bào val + test $(date +%T)"
python - <<'PY'
import pandas as pd, os
L = "logs"
d = pd.concat([pd.read_csv(f"{L}/codetr_raw_val.csv"), pd.read_csv(f"{L}/codetr_raw_test.csv")]).drop_duplicates()
d.to_csv(f"{L}/codetr_raw_all.csv", index=False); print(d.image_filename.nunique(), "ảnh")
PY
python -u $S/codetr/codetr_points.py --inp $L/codetr_raw_all.csv --name codetr
echo "=== 3/7 nút (t18) $(date +%T)"
python -u $S/t18_match_nodes.py --cells cells_codetr.csv --out nodes_codetr.csv 2>&1 | tail -n 12
ln -sfn $W/ms_bg $W/ms_bgC
for f in 0 1 2 3 4; do
  echo "=== 4/7 v5 predict fold $f trên nút Co-DETR (val + test) $(date +%T)"
  python -u $S/t62_mslora.py --save ms_bgC --nodes nodes_codetr.csv --predict --pred_name MS_bgC_f$f --splits val test --folds $f 2>&1 | grep -a --line-buffered -E "nút|Error|Traceback"
done
python -u $S/ablation_study/t123_avg_folds.py --name MS_bgC
echo "=== 5/7 t76 dump (train giữ RT-DETR, val / test = Co-DETR) $(date +%T)"
python -u $S/t76_gnn_context.py dump --save ms_bgC --oof MS_bg_oofall --base MS_bgC 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a --line-buffered -v -E "it/s|s/it|warn" | tail -n 12
echo "=== 6/7 t90 head cây $(date +%T)"
python -u $S/ablation_study/t90_group_tree.py --save ms_bgC --oof MS_bg_oofall --base MS_bgC --base_fold "MS_bgC_f{f}" --cfg flat_allR --suffix _cw0 --write 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a --line-buffered -E "^==|^v5:|Error|Traceback"
set +e
echo "=== 7/7 t51 (val bị thổi phồng nếu Co-DETR đã thấy val) $(date +%T)"
python -u $S/t51_submit.py --preds MS_bgC_t90_flat_allR_cw0 --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out t51_cdetr_v6 2>&1 | grep -a -E "mAP [0-9]|final:"
python -u $S/t51_submit.py --preds MS_bgC_t90_flat_allR_cw0 --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 20 --gamma 1 --la_tau 1 --alpha_cls ENDO:0.5 INFL:0.5 LSIL:0.75 NILM:0.75 --gamma_cls HSIL ASCH --gamma_c 2.5 --out t51_cdetr_v8 2>&1 | grep -a -E "mAP [0-9]|final:"
python -u $S/ablation_study/t92_class_ap.py t51_m3_all t51_cdetr_v6 t51_cdetr_v8 2>&1 | grep -v -i -E "warn|pytree"
echo "   file nộp: outputs/pipeline_3/t51_cdetr_v6/results_final.csv , outputs/pipeline_3/t51_cdetr_v8/results_final.csv"
echo "=== DONE $(date +%T)"
