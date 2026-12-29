#!/bin/bash
# T145 · FILE NỘP KAGGLE cho một detector Co-DETR tự fine-tune (ft_base / ft_sord / ft_orcu ...), từ <WORK>/<DET>_raw.csv (PART=infer của run_codetr_ft.sh).
#   MODE=det  : CHỈ detector — lớp + điểm của Co-DETR, nộp thẳng (box 100x100, 100 box / lớp / ảnh như bộ chấm). CPU, ~1 phút.
#               -> so detector với detector (top1 gốc vs ft_base vs ft_orcu) trên final.
#   MODE=full : pipeline TỐT NHẤT (0.19864) thay detector top1 bằng DET: điểm tế bào -> nút -> v5 5 fold (GPU >= 5 GB, không thì CPU rất chậm)
#               -> t76 dump -> v6 LightGBM 5 seed -> T134 objectness (Tier66, học trên val sạch của DET) -> t51 objg. ~2–3 giờ.
#               -> detector mới có làm điểm CUỐI tăng không (so với 0.19864 của top1).
#   DET=ft_orcu MODE=det  bash scripts/experiments/run_det_kaggle.sh
#   DET=ft_orcu MODE=full nohup bash scripts/experiments/run_det_kaggle.sh > logs/kaggle_ft_orcu.log 2>&1 &
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"; source "$REPO/configs/riva_env.sh" 2>/dev/null || true
export PYTHONPATH="$SRC:$SRC/stage0:$SRC/stage1:$SRC/stage2:$SRC/stage3${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
W=${RIVA3_WORK:?thiếu RIVA3_WORK}; O=${RIVA3_OUT:?thiếu RIVA3_OUT}; DET=${DET:?đặt DET=ft_orcu (hoặc ft_base, ft_sord, top1)}; MODE=${MODE:-det}
RAW=$W/${DET}_raw.csv; [ "$DET" = top1 ] && RAW=$W/top1_raw.csv
[ -s "$RAW" ] || { echo "!! không thấy $RAW (chạy PART=infer TAG=$DET của run_codetr_ft.sh trước)"; exit 1; }
command -v python >/dev/null || { echo "!! chưa bật env: chạy  conda activate riva  rồi chạy lại"; exit 1; }
echo "== DET=$DET MODE=$MODE | $RAW   $(date +%H:%M)"

if [ "$MODE" = det ]; then
  python - "$RAW" "$O/det_only_$DET" <<'EOF'
import sys
from pathlib import Path
import numpy as np, pandas as pd
from config import ANN_DIR, images_of
from t51_submit import official_map
raw = pd.read_csv(sys.argv[1]); d = Path(sys.argv[2]); d.mkdir(parents=True, exist_ok=True)
def rows(names):
    p = raw[raw.image_filename.isin(names)].sort_values("conf", ascending=False, kind="stable").groupby(["image_filename", "class"]).head(100)
    return pd.DataFrame(dict(image_filename=p.image_filename.to_numpy(), x=p.x.to_numpy(), y=p.y.to_numpy(), width=100.0, height=100.0,
                             conf=p.conf.to_numpy(), **{"class": p["class"].to_numpy().astype(int)})).reset_index(drop=True)
gt = pd.read_csv(ANN_DIR / "val.csv"); v = rows(set(gt.image_filename))
m = official_map(v, gt[["image_filename", "x", "y", "width", "height", "class"]]); print(f"   val (chỉ detector): mAP {m['map']:.4f} | mAP50 {m['map_50']:.4f}")
for tag, split in (("test_prelim", "test"), ("final", "final")):
    names = set(images_of(split)); s = rows(names); s.insert(0, "id", np.arange(len(s))); s.to_csv(d / f"results_{tag}.csv", index=False)
    print(f"   {tag}: {s.image_filename.nunique()}/{len(names)} ảnh, {len(s)} dòng -> {d / f'results_{tag}.csv'}")
EOF
  [ $? = 0 ] || { echo "!! tạo file nộp lỗi"; exit 1; }
  echo "=== DONE det_only $DET $(date +%H:%M)"; exit 0
fi

# ---------------- MODE=full: pipeline tốt nhất với detector DET ----------------
SV=ms_bg_$DET; B=MS_bg_$DET; TAG=$DET; MIN_FREE=${MIN_FREE:-5000}
PRED=${B}_t90_flat_allR_lgbm${TAG}_mean
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1); DEV=cpu
[ -n "$FREE" ] && [ "$FREE" -ge "$MIN_FREE" ] && DEV=cuda
echo "== GPU trống ${FREE:-?} MiB -> v5 chạy trên $DEV"
echo "== [1] box -> điểm tế bào (gộp <= 8 px) -> nodes_$DET.csv   $(date +%H:%M)"
python -u "$SRC/stage1/co-detr/codetr_points.py" --inp "$RAW" --name $DET || exit 1
python -u "$SRC/stage1/t18_match_nodes.py" --cells cells_$DET.csv --out nodes_$DET.csv 2>&1 | tail -4
echo "== [2] v5 (checkpoint ms_bgC, KHÔNG train lại) dự đoán nút val / test / final   $(date +%H:%M)"
[ -L "$W/$SV" ] && [ ! -e "$W/$SV/fold0.pt" ] && rm -f "$W/$SV"
if [ ! -e "$W/$SV/fold0.pt" ]; then
  CKD=$(readlink -f "$W/ms_bgT1" 2>/dev/null); [ -f "$CKD/fold0.pt" ] || CKD=$W/ms_bgC
  [ -f "$CKD/fold0.pt" ] || { echo "!! không thấy checkpoint v5 (ms_bgT1 / ms_bgC)"; exit 1; }
  ln -sfn "$CKD" "$W/$SV"; echo "   checkpoint v5: $CKD"
fi
for f in 0 1 2 3 4; do
  if [ -f "$W/stage4/pred_${B}_f$f.csv" ]; then echo "   fold $f: đã có"; continue; fi
  echo "   fold $f   $(date +%H:%M)"
  python -u "$SRC/stage2/t62_mslora.py" --save $SV --nodes nodes_$DET.csv --predict --pred_name ${B}_f$f --splits val test --folds $f --device $DEV 2>&1 \
    | stdbuf -oL tr '\r' '\n' | grep --line-buffered -a -E "mAP|->|Error|Traceback|it/s|s/it|%\|" \
    | awk '/it\/s|s\/it|%\|/ { if (n++ % 20) next } { print; fflush() }' || exit 1
done
python -u "$SRC/stage2/t123_avg_folds.py" --name $B || exit 1
echo "== [3] t76 dump (z train chép từ ms_bgC)   $(date +%H:%M)"
python -u "$SRC/stage2/t76_gnn_context.py" dump --save $SV --oof MS_bg_oofall --base $B --reuse_train ms_bgC --eval_bs ${EVAL_BS:-32} --device $DEV 2>&1 \
  | grep --line-buffered -a -E "^train|^eval|z_train|dump fold|^->|!!|Error|Traceback" || exit 1
echo "== [4] v6 LightGBM 5 seed   $(date +%H:%M)"
SAVE=$SV BASE=$B OOF=MS_bg_oofall TAG=$TAG ENGINES=lgbm bash "$REPO/scripts/experiments/exp_seeds.sh" 2>&1 | grep -a -E "t51 val|seed|Error|Traceback|engine|lgbm"
[ -f "$W/stage4/pred_$PRED.csv" ] || { echo "!! thiếu pred_$PRED.csv"; exit 1; }
echo "== [5] T134 objectness (Tier66, học trên val sạch của $DET, 5 fold theo ảnh)   $(date +%H:%M)"
python -u "$SRC/stage3/t134_objectness.py" --pred $PRED --tier66 2>&1 | grep -a -v "tier66 [0-9]*[1-9] ảnh" || exit 1
C="--topk 8 --box 100 --dedup 8 --merge_px 16 --la_tau 1"
echo "== [6] t51: v6 (chưa T134) và T134 objg (cấu hình nộp 0.19864: α 1.25 γ 0.5, quét quanh đó trên val)   $(date +%H:%M)"
python -u "$SRC/stage3/t51_submit.py" --preds $PRED $C --alpha 1.25 --gamma 1 --out kaggle_${DET}_v6 2>&1 | grep -a -E "mAP [0-9]|final:|Error|Traceback"
python -u "$SRC/stage3/t51_submit.py" --preds ${PRED}_objg $C --alpha 1 1.25 1.5 --gamma 0.5 1 --out kaggle_${DET}_objg 2>&1 | grep -a -E "mAP [0-9]|tốt nhất|final:|Error|Traceback"
echo "File nộp:"
echo "   $O/kaggle_${DET}_objg/results_final.csv   (pipeline đầy đủ, so với 0.19864 của top1)"
echo "   $O/kaggle_${DET}_v6/results_final.csv     (chưa T134, so với 0.19125 của top1)"
echo "=== DONE full $DET $(date +%H:%M)"
