#!/bin/bash
# Đặc trưng nhân mới có thêm thông tin ngoài v5 + hình thái v6 không (CPU ~15 phút: ~10 phút trích đặc trưng + ~5 phút đo). Chạy từ gốc repo.
source "$(dirname "$0")/../_common.sh"; set -e
step "1/2 trích đặc trưng nhân cho mọi tế bào GT (train + val)"; [ -f "$RIVA3_OUT/an_infl/cell_features.csv" ] && grep -q gx "$RIVA3_OUT/an_infl/cell_features.csv" || python -u "$SRC/ablation_study/an_infl_features.py" 2>&1 | grep -a -v -i -E "warn|return dict" | tail -n 45
step "2/2 giá trị cộng thêm so với v5 + hình thái v6"; python -u "$SRC/ablation_study/an_infl_addvalue.py" 2>&1 | grep -a -v -i warn
step "DONE"
