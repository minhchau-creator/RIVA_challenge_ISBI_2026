#!/bin/bash
# v7 #18: head "ĐƯỢC GÁN NHÃN" riêng, song song head lớp, thay / trộn p_tb của v5 trong conf = det^1.25 · p(c) · p_tb^γ. Chỉ CPU, ~25 phút.
#   none = v6 | full = thay hẳn | mono = thay, ràng buộc đơn điệu theo det & p_tb v5 | mix = mono trộn log-odds 50/50 với v5
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t99_obj.sh > logs/t99.log 2>&1 &
S=src; T90="python -u $S/ablation_study/t90_group_tree.py --cfg flat_allR --write"
T51="python -u $S/t51_submit.py --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --la_tau 1"
OUTS=()

for o in none full mono mix; do
  echo "=== obj $o: t90 $(date +%T)"
  $T90 --obj $o --obj_leaf 200 --suffix _obj_$o 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a --line-buffered -E "^== flat|Error|Traceback" | sed "s/^/[$o] /"
  for g in 1 0.5; do
    r=$($T51 --preds MS_bg_t90_flat_allR_obj_$o --gamma $g --out t51_t99_${o}_g$g 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "[$o] t51 τ=1 γ=$g: $r"; OUTS+=("t51_t99_${o}_g$g")
  done
done

echo "=== AP từng lớp (γ=1) $(date +%T)"
python -u $S/ablation_study/t92_class_ap.py t51_v5_tau1 t51_t99_none_g1 t51_t99_full_g1 t51_t99_mono_g1 t51_t99_mix_g1 2>&1 | grep -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
