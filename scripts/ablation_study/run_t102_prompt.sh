#!/bin/bash
# v7: mask nhân THEO PROMPT (điểm RT-DETR -> SAM gốc, không fine-tune) thay CellposeSAM cho nhóm B (và A).
# Bước 1 cần GPU (~30–60 phút, có resume: chạy lại sẽ tiếp từ ảnh dừng). Chạy từ gốc repo:
#   nohup bash scripts/ablation_study/run_t102_prompt.sh > logs/t102.log 2>&1 &
# Ba bản so với v6 (t51 τ=1 .2203, cổng .2253):
#   v7pB  = B từ mask SAM, A vẫn từ CellposeSAM      (chỉ sửa lệch nút <-> mask)
#   v7pAB = A và B đều từ mask SAM                    (KHÔNG còn CellposeSAM trong pipeline)
S=src
T51="python -u $S/t51_submit.py --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"

echo "=== bước 1/3: SAM theo prompt cho mọi nút $(date +%T)"
python -u $S/ablation_study/t102_prompt_mask.py --model ${SAM_MODEL:-facebook/sam-vit-huge} 2>&1 | grep -a --line-buffered -E "^\[t102\]|^->|Error|Traceback|error"
echo "=== bước 2/3: t90 flat_allR với hình thái mới $(date +%T)"
python -u $S/ablation_study/t90_group_tree.py --cfg flat_allR --morph morph_prompt.npy --ctx cellpose --suffix _v7pB --write 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a --line-buffered -E "^==|^v5:|hình thái|Error|Traceback"
python -u $S/ablation_study/t90_group_tree.py --cfg flat_allR --morph morph_prompt.npy --ctx prompt --suffix _v7pAB --write 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a --line-buffered -E "^==|^v5:|hình thái|Error|Traceback"
echo "=== bước 3/3: t51 τ=1 + AP từng lớp $(date +%T)"
for p in v7pB v7pAB; do
  r=$($T51 --preds MS_bg_t90_flat_allR_$p --out t51_$p 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "$p τ=1: $r   (v6 .2203, cổng .2253)"
done
python -u $S/ablation_study/t92_class_ap.py t51_t90_flat_allR_cw0_tau1 t51_v7pB t51_v7pAB 2>&1 | grep -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
