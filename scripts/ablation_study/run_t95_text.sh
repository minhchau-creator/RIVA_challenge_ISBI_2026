#!/bin/bash
# v7 #11: text encoder (BiomedCLIP) làm mỏ neo lớp, bổ trợ UNI2-h. Chỉ CPU, ~20 phút (lần đầu tải BiomedCLIP ~800 MB).
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t95_text.sh > logs/t95.log 2>&1 &
S=src; ENC=${ENC:-biomedclip}
T51="python -u $S/t51_submit.py --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"
HF="env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1"; [ "$ENC" = conch ] && HF=""   # CONCH là model gated: cần giữ HF_TOKEN

echo "=== bước 1/5: mô tả lớp -> text encoder ($ENC), ma trận cosine $(date +%T)"
$HF python -u $S/ablation_study/t95_text_anchor.py sim --enc $ENC 2>&1 | grep -a -v -i -E "warn|pytree" || { echo "=== LỖI bước 1"; exit 1; }
[ -f outputs/pipeline_3/t95_text_anchor/text_$ENC.npy ] || { echo "=== LỖI: không có text_$ENC.npy (thiếu thư viện / không tải được model)"; exit 1; }

echo "=== bước 2/5: head text-anchored vs control trên z (CV + val) $(date +%T)"
python -u $S/ablation_study/t95_text_anchor.py head --enc $ENC --proto ${PROTO:-lse} --cw_pow ${CW:-0.5} 2>&1 | grep -a -v -i -E "warn|pytree" || { echo "=== LỖI bước 2"; exit 1; }

echo "=== bước 3/5: t90 flat_allR / + T (text) / + Tc (control) $(date +%T)"
python -u $S/ablation_study/t90_group_tree.py --cfg flat_allR flat_allRT flat_allRTc --text_enc $ENC --suffix _cw0 --write 2>&1 | tr '\r' '\n' | grep -a -E "^==|^v5:|nhóm T|Error|LỖI"

echo "=== bước 4/5: t51 τ=1 $(date +%T)"
for c in flat_allR flat_allRT flat_allRTc; do
  r=$($T51 --preds MS_bg_t90_${c}_cw0 --out t51_t90_${c}_cw0_tau1 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "$c tau 1: $r"
done

echo "=== bước 5/5: AP từng lớp $(date +%T)"
python -u $S/ablation_study/t92_class_ap.py t51_v5_tau1 t51_t90_flat_allR_cw0_tau1 t51_t90_flat_allRT_cw0_tau1 t51_t90_flat_allRTc_cw0_tau1 2>&1 | grep -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
