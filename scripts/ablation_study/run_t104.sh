#!/bin/bash
# T104 = (1) τ riêng cho ASCUS / ASCH  +  (2) nhóm P "thói quen gán nhãn" (T103: bác sĩ gán tế bào ĐỨNG RIÊNG + ngân sách theo ảnh). Chỉ CPU, ~20–30 phút.
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_t104.sh > logs/t104.log 2>&1 &
# So với v6: t51 τ=1 .2203 | cổng nộp final .2253
# (1) τ riêng theo lớp: log p'(c) = log p(c) + τ·log prior(c) + b_c  -> với 1 lớp, "τ riêng" ≡ cộng hằng số b_c vào logit lớp đó rồi chuẩn hoá lại
#     (= --bias_cls/--bias của t51). b > 0: rải cược sang ASC nhiều hơn; b < 0: ít hơn. Lưới chọn TRÊN val -> lạc quan, phải qua cổng.
# (2a) P vào head LỚP (flat_allRP)  — P có giúp phân loại không
# (2b) P vào head "ĐƯỢC GÁN NHÃN" học trên val (t99b nodet_mixP / nodet_fullP; đối chứng nodet_mix = #18a .2217) — đúng ý thầy
S=src
T51="python -u $S/t51_submit.py --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1"
V6=MS_bg_t90_flat_allR_cw0
B="-1 -0.5 0 0.5 1 1.5 2"

echo "=== bước 1/4: τ riêng ASCUS / ASCH trên v6 $(date +%T)"
for c in ASCUS ASCH "ASCUS ASCH"; do
  t=$(echo $c | tr ' ' '_'); echo "--- lớp: $c"
  $T51 --preds $V6 --bias_cls $c --bias $B --out t51_t104_b_$t 2>&1 | grep -a --line-buffered -o -E "bias=[-0-9.]+|mAP [0-9.]+ |Error.*|Traceback.*" | paste -sd' ' | sed 's/ bias=/\n  bias=/g'
done
echo "=== bước 2/4: nhóm P vào head lớp (flat_allRP) $(date +%T)"
python -u $S/ablation_study/t90_group_tree.py --cfg flat_allRP --suffix _cw0 --write 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a --line-buffered -E "^==|^v5:|nhóm P|Error|Traceback"
r=$($T51 --preds MS_bg_t90_flat_allRP_cw0 --out t51_t90_flat_allRP_cw0_tau1 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "flat_allRP τ=1: $r   (v6 .2203, cổng .2253)"
echo "=== bước 3/4: nhóm P vào head 'được gán nhãn' học trên val $(date +%T)"
python -u $S/ablation_study/t99b_obj_val.py --variants nodet_mix nodet_mixP nodet_fullP --write 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a --line-buffered -E "^==|^v6|^nút|nhóm P|->|Error|Traceback"
for v in nodet_mix nodet_mixP nodet_fullP; do
  r=$($T51 --preds MS_bg_t90_obj_${v}_val --out t51_t104_${v} 2>&1 | grep -a -o -E "mAP [0-9.]+ |Error.*"); echo "[$v] γ=1: $r   (#18a nodet_mix cũ .2217)"
done
echo "=== bước 4/4: AP từng lớp $(date +%T)"
python -u $S/ablation_study/t92_class_ap.py t51_t90_flat_allR_cw0_tau1 t51_t104_b_ASCUS t51_t104_b_ASCH t51_t104_b_ASCUS_ASCH t51_t90_flat_allRP_cw0_tau1 t51_t104_nodet_mix t51_t104_nodet_mixP t51_t104_nodet_fullP 2>&1 | grep -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
