#!/bin/bash
# KIỂM TRA CÁC NÚM VẶN D trên nền v8 (val .2287, final .17762). Chạy từ gốc repo:
#   nohup bash scripts/ablation_study/run_d.sh > logs/d.log 2>&1 &
# D3 dùng GPU (~5–10 phút), D1/D2/D4 dùng CPU. Tổng ~40–60 phút.
S=src
echo "=== D3: TTA cho detector (GPU) $(date +%T)"
python -u $S/ablation_study/t125_det_tta.py predict 2>&1 | grep -a -E "ảnh ×|Error|Traceback"
python -u $S/ablation_study/t125_det_tta.py rescore 2>&1 | grep -a -E "lật|->|Error|Traceback"
r=$(python -u $S/t51_submit.py --preds MS_bg_t90_flat_allR_cw0_dtta --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 20 --gamma 1 --la_tau 1 --alpha_cls ENDO:0.5 INFL:0.5 LSIL:0.75 NILM:0.75 --gamma_cls HSIL ASCH --gamma_c 2.5 --out t51_d3_dtta 2>&1 | grep -a -o -E "mAP [0-9.]+ \| mAP50 [0-9.]+ \| mAP75 [0-9.]+|Error.*"); echo "D3 det TTA + v8: $r   (v8 .2287 | .3135 | .2711)"
echo "=== D4: số chiều PCA của z trong head cây (CPU) $(date +%T)"
for n in 32 128; do
  python -u $S/ablation_study/t90_group_tree.py --cfg flat_allR --pca $n --suffix _p$n --write 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a -E "^== flat|Error|Traceback"
  r=$(python -u $S/t51_submit.py --preds MS_bg_t90_flat_allR_p$n --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 20 --gamma 1 --la_tau 1 --alpha_cls ENDO:0.5 INFL:0.5 LSIL:0.75 NILM:0.75 --gamma_cls HSIL ASCH --gamma_c 2.5 --out t51_d4_p$n 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "D4 PCA $n + v8: $r   (v8 PCA 64: .2287)"
done
echo "=== D1 + D2: chuẩn hoá det theo ảnh, quét chung (α, γ) từng lớp, jackknife + bootstrap (CPU) $(date +%T)"
python -u $S/ablation_study/t124_dknobs.py 2>&1 | grep -a -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
