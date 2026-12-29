#!/bin/bash
# Head v6 bằng TabPFN v2 thay HGB (cùng đặc trưng flat_allR, cùng OOF / CV). GPU (T4 được), ~30-60 phút. Chạy từ gốc repo:  bash scripts/ablation_study/exp_tabpfn.sh
# Cổng (SẠCH): CV mAP head trên nút train OOF — HGB v6 = +.0128 (4/5 fold dương). TabPFN cần >= +.016 và >= 4/5 -> mới nộp.
# Phụ: confusion / macro-F1 trên tế bào val (sạch cho phân loại). File nộp: /kaggle/working/submission_tabpfn.csv
source "$(dirname "$0")/../_common.sh"; set -e
python -c "import tabpfn" 2>/dev/null || pip install -q tabpfn
step "1/3 t90 flat_allR, engine TabPFN"
python -u "$SRC/ablation_study/t90_group_tree.py" --save ms_bgC --oof MS_bg_oofall --base MS_bgC --base_fold "MS_bgC_f{f}" --cfg flat_allR --engine tabpfn --suffix _tabpfn --write 2>&1 | grep -a -v -i warn
step "2/3 confusion val: HGB (v6) vs TabPFN"
python -u "$SRC/ablation_study/an_head_confusion.py" MS_bgC_t90_flat_allR_cw0 MS_bgC_t90_flat_allR_tabpfn
step "3/3 t51 hậu xử lý v6 -> file nộp"
python -u "$SRC/t51_submit.py" --preds MS_bgC_t90_flat_allR_tabpfn --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out tabpfn 2>&1 | grep -a "mAP"
cp "$RIVA3_OUT/tabpfn/results_final.csv" /kaggle/working/submission_tabpfn.csv; step "DONE -> /kaggle/working/submission_tabpfn.csv (chỉ nộp nếu qua cổng CV)"
