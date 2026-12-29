#!/bin/bash
# Chọn điểm "lưng chừng" bằng CV mAP CÓ det (fold_map trên OOF train, RT-DETR) thay vì val Co-DETR / AP mức nút (cả hai đã chọn sai geo0.5).
# Kiểm chứng thước đo: final đã biết ASCH:ud:0.5 = +.0011, ASCH:geo:0.5 = −.0039 -> CV phải xếp ud0.5 > geo0.5.
# Chạy từ repo sau khi kích hoạt env:  bash scripts/ablation_study/exp_btw_cv.sh 2>&1 | tee logs/btw_cv.log
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"
export PYTHONPATH="$SRC:$SRC/stages:$SRC/codetr:$SRC/ablation_study${PYTHONPATH:+:$PYTHONPATH}"
V="ASCH:ud:0.5 ASCH:geo:0.5 ASCH:ud:0.25 ASCH:ud:1 ASCH:ud:2 ASCH:add:0.5 ASCH:add:1 ASCH:geo:0.25
   ASCUS:ud:0.5 ASCUS:ud:1 ASCUS:add:0.5 HSIL:ud:0.5 HSIL:ud:1 LSIL:ud:0.5 LSIL:ud:1 SCC:ud:0.5 ENDO:ud:0.5 INFL:ud:0.5 NILM:ud:0.5
   ASCH:ud:0.5+HSIL:ud:0.5 ASCH:ud:1+HSIL:ud:0.5+LSIL:ud:0.5"
echo "== t90 flat_allR + --btw ($(echo $V | wc -w) biến thể)  $(date +%H:%M)"
python -u "$SRC/ablation_study/t90_group_tree.py" --save ms_bgC --oof MS_bg_oofall --base MS_bgC --base_fold "MS_bgC_f{f}" --cfg flat_allR --suffix _btwcv --btw $V --write 2>&1 \
  | grep --line-buffered -a -v -i warn | grep --line-buffered -a -v -E "CV fold|-> .*pred_"
echo "=== DONE"
