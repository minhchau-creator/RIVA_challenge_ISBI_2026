#!/bin/bash
# T156h — công thức conf cho head của thầy. maxnorm (T149) giúp v6 nhưng HẠI head trên val (.2225 -> .2156) -> thử conf cũ (pow1) có / không T134,
#   cùng cấu hình α 1.25, τ 1, top-8 như các bản đã nộp; mốc v6 tính cùng cách. Kèm kiểm tra: hai head có cùng lớp top trên nút val không
#   (giải thích vì sao maxnorm cho 2 head CÙNG .2156 / .2221).
#   bash scripts/experiments/run_t156h_conf.sh 2>&1 | tee logs/t156h_conf.log
source "$(dirname "$0")/../_common.sh"; set -o pipefail
SV=${SV:-ms_bgT1}; V6=MS_bgT1_t90_flat_allR_lgbmT1_mean
for P in ADV_h_r_vk_$SV ADV_h_mrel_r_vk_$SV $V6; do
  case $P in $V6) T=t156h_ref;; *r_vk_$SV) T=t156h_${P#ADV_h_}; T=${T%_$SV};; esac
  step "[$P] conf cũ (pow1): không T134 (γ1) | có T134 objg (γ0.5, cấu hình nộp 0.19864)"
  V6_PRED=$P T150_PREFIX=$T python -u "$SRC/experiments/t149_v6_conf.py" --write v6:pow1:1.25:1:1:8 v6objg:pow1:1.25:0.5:1:8 2>&1 | grep -a -E "^->|Error|Traceback" | sed 's/^/   /'
done
step "[kiểm tra] lớp top (sau τ 1) trên nút val: head r_vk vs mrel_r_vk vs v6"
python - "$W/stage4" "$SV" "$V6" <<'EOF'
import sys
import numpy as np
import pandas as pd
st, sv, v6 = sys.argv[1:]
ann = pd.read_csv(__import__("config").ANN_DIR / "train.csv"); pr = np.bincount(ann["class"].astype(int), minlength=8) / len(ann)
def top(n):
    d = pd.read_csv(f"{st}/pred_{n}.csv"); d = d[(d.split == "val") & ~d.source_gt.astype(bool)]
    L = d[[f"logit_{c}" for c in range(8)]].to_numpy() + np.log(pr); P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    return P.argmax(1), np.sort(P, 1)[:, -2] / P.max(1)
a, ra = top(f"ADV_h_r_vk_{sv}"); b, rb = top(f"ADV_h_mrel_r_vk_{sv}"); c, rc = top(v6)
print(f"   lớp top trùng: r_vk~mrel_r_vk {np.mean(a == b):.1%} | r_vk~v6 {np.mean(a == c):.1%}")
print(f"   tỉ lệ p_lớp2 / p_top TB (maxnorm cho lớp phụ điểm = tỉ lệ này × det): r_vk {ra.mean():.3f} | mrel_r_vk {rb.mean():.3f} | v6 {rc.mean():.3f}")
EOF
step "DONE t156h_conf"
