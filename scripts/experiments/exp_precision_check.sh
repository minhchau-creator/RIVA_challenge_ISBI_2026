#!/bin/bash
# KIỂM TRA fp16 (T4) có làm hỏng UNI2-h + LoRA không: lấy checkpoint v5 fold 0 TRAIN TRÊN 5090 (ms_bg/fold0.pt, có trong artifacts), chỉ DỰ ĐOÁN
# nút Co-DETR (val + test) trên T4 bằng fp16 và fp32, so với dự đoán của chính checkpoint đó trên server (bf16: pred_MS_bgC_f0.csv). GPU ~30-45 phút.
# Chạy từ gốc repo:  bash scripts/experiments/exp_precision_check.sh
source "$(dirname "$0")/../_common.sh"; set -e -o pipefail
[ -f "$W/ms_bg/fold0.pt" ] && [ -f "$W/stage4/pred_MS_bgC_f0.csv" ] || { echo "thiếu ms_bg/fold0.pt hoặc pred_MS_bgC_f0.csv trong $W"; exit 1; }
for pr in fp16 fp32; do
  step "dự đoán fold 0 (checkpoint 5090) bằng $pr trên $(python -c 'import torch; print(torch.cuda.get_device_name(0))')"
  [ -f "$W/stage4/pred_PREC_${pr}.csv" ] || RIVA_AMP=$pr python -u "$SRC/stage2/t62_mslora.py" --save ms_bg --nodes nodes_codetr.csv --predict --pred_name PREC_${pr} --splits val test --folds 0 2>&1 | grep -a -E "nút|Error|Traceback"
done
python - <<'PY'
import numpy as np, pandas as pd, os
W = os.environ["RIVA3_WORK"] + "/stage4/"
S = pd.read_csv(W + "pred_MS_bgC_f0.csv").set_index("node_id")
L = [f"logit_{c}" for c in range(8)]
for pr in ("fp16", "fp32"):
    T = pd.read_csv(W + f"pred_PREC_{pr}.csv").set_index("node_id").reindex(S.index)
    d = (T[L] - S[L]).abs().to_numpy(); am = (T[L].to_numpy().argmax(1) == S[L].to_numpy().argmax(1)).mean()
    print(f"{pr}: so với server (bf16) | |Δ log p(c|tb)| TB {d.mean():.4f}, p99 {np.percentile(d, 99):.3f} | cùng argmax {100 * am:.2f}% | "
          f"tương quan p_tb {np.corrcoef(T.plab, S.plab)[0, 1]:.5f} | |Δ p_tb| TB {np.abs(T.plab - S.plab).mean():.4f}", flush=True)
PY
for n in MS_bgC_f0 PREC_fp16 PREC_fp32; do
  python -u "$SRC/stage3/t51_submit.py" --preds $n --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out prec_$n 2>&1 | grep -a "mAP [0-9]" | sed "s/^/[$n] /"
done
step "DONE (cùng checkpoint: nếu fp16 lệch xa server mà fp32 khớp -> fp16 làm hỏng; nếu cả hai khớp -> chênh .3779/.2893 nằm ở quá trình TRAIN)"
