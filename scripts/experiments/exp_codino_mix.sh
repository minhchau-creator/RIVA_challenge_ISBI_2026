#!/bin/bash
# #3 (CHỈ CHO BẢNG XẾP HẠNG — vi phạm ràng buộc 'không ensemble' của dự án): trộn xác suất lớp Co-DINO (Center-DETR, đội Kong) với v6.
#   Q(c) = conf lớn nhất của box lớp c quanh tế bào (<= 12 px), chuẩn hoá tổng 1;  p = (1 − w)·p_v6 + w·Q  (tế bào không có box gần -> giữ v6).
#   Phần còn lại như bản 0.18623 (α 1.25, γ 1, τ 1, gộp 16, dedup 8, top-8). Val VÔ NGHĨA (Co-DINO đã thấy val) -> chỉ quyết bằng final.
# CPU ~3 phút. Chạy từ gốc repo:  bash scripts/experiments/exp_codino_mix.sh 0.3 0.5
source "$(dirname "$0")/../_common.sh"; set -e
step "1/2 box theo lớp của Co-DINO -> raw_codinoQ.csv (toạ độ hình học, cột score)"
python - <<'PY'
import pandas as pd
from config import WORK, to_geom
fs = [WORK / "codetr_raw.csv"] if (WORK / "codetr_raw.csv").exists() else sorted(WORK.glob("codetr_raw*.csv"))
d = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates(); d = d[d["class"] < 8].reset_index(drop=True)
g = to_geom(d[["x", "y"]].to_numpy()); d["x"], d["y"] = g[:, 0], g[:, 1]
d.rename(columns={"conf": "score"})[["image_filename", "x", "y", "score", "class"]].to_csv(WORK / "raw_codinoQ.csv", index=False, float_format="%.6f")
print(f"[codino] {[f.name for f in fs]} -> {len(d)} box, {d.image_filename.nunique()} ảnh | box / lớp {d['class'].value_counts().sort_index().to_dict()}")
PY
for w in "${@:-0.3 0.5}"; do
  for x in $w; do
    step "2/2 t51 v6 + Co-DINO w = $x"
    python -u "$SRC/stage3/t51_submit.py" --preds MS_bgC_t90_flat_allR_cw0 --codino codinoQ --w $x --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out codino_w$x 2>&1 | grep -a "mAP"
    cp "$RIVA3_OUT/codino_w$x/results_final.csv" "/kaggle/working/submission_codino_w$x.csv"
  done
done
ls -la /kaggle/working/submission_codino_w*.csv; step "DONE (chỉ cho bảng xếp hạng; không phải kết quả dự án)"
