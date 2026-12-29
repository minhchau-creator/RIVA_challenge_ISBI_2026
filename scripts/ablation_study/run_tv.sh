#!/bin/bash
# Ưu tiên 3 (bản rẻ) — TV-head: giữ v5, head HGB (v6) học thêm trên nút VAL có nhãn (+56 ASCH, +37 ASCUS, …), hậu xử lý v8. CPU ~5 phút.
# LƯU Ý: val đã vào train -> mAP val in ra bị THỔI PHỒNG, chỉ để kiểm tra chạy đúng; muốn biết thật phải nộp final.
S=src
python -u $S/ablation_study/t90_group_tree.py --cfg flat_allR --suffix _cw0 --write --tv 2>&1 | stdbuf -oL tr '\r' '\n' | grep -a -E "^==|Error|Traceback|->"
python -u $S/t51_submit.py --preds MS_bg_t90_flat_allR_tv_cw0 --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 20 --gamma 1 --la_tau 1 --alpha_cls ENDO:0.5 INFL:0.5 LSIL:0.75 NILM:0.75 --gamma_cls HSIL ASCH --gamma_c 2.5 --out t51_v8_tv 2>&1 | grep -a -E "mAP [0-9]|final:"
echo "   file nộp: outputs/pipeline_3/t51_v8_tv/results_final.csv"
echo "=== DONE"
