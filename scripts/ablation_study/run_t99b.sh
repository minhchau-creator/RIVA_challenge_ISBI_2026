#!/bin/bash
# v7 #18a/#18b: head "được gán nhãn" học trên VAL (detector out-of-sample), CV theo slide trên val. Chỉ CPU, ~15 phút.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t99b.sh > logs/t99b.log 2>&1 &
S=src; V="det_full det_mix nodet_full nodet_mix"
T51="python -u $S/t51_submit.py --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --la_tau 1"

echo "=== bước 1/3: head lớp v6 + head 'được gán nhãn' trên val (CV theo slide) $(date +%T)"
python -u $S/ablation_study/t99b_obj_val.py --write 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a --line-buffered -E "^==|^v6|^nút|->|Error|Traceback"
echo "=== bước 2/3: t51 τ=1 (val dùng p OOF của head) $(date +%T)"
for v in $V; do for g in 1 0.5; do
  r=$($T51 --preds MS_bg_t90_obj_${v}_val --gamma $g --out t51_t99b_${v}_g$g 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "[$v] γ=$g: $r"
done; done
echo "=== bước 3/3: AP từng lớp (γ=1) $(date +%T)"
python -u $S/ablation_study/t92_class_ap.py t51_v5_tau1 t51_t90_flat_allR_cw0_tau1 $(for v in $V; do echo -n "t51_t99b_${v}_g1 "; done) 2>&1 | grep -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
