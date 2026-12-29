#!/bin/bash
# DỰNG LẠI STAGE 2 ĐẦY ĐỦ (5 fold v5 + head v6) với cách train mới, rồi stage 3 -> file nộp so được với 0.18623. Kaggle T4, chạy bằng Save Version.
#   PART=train : train các fold còn thiếu (mỗi fold <= MAX_HOURS giờ), sau MỖI fold đẩy checkpoint lên dataset Kaggle RIÊNG TƯ <user>/riva-ckpt-<save>
#   PART=post  : (cần đủ 5 fold) OOF ảnh train + dự đoán nút Co-DETR từng fold + t76 dump + t90 head v6 + t51 -> /kaggle/working/submission_full_<save>.csv
#   PART=all   : train rồi post nếu còn giờ (TIME_BUDGET_H, mặc định 11 giờ cho giới hạn 12 giờ của Kaggle)
# Chạy lại được: checkpoint lấy từ dataset (và từ /kaggle/input nếu có gắn output version cũ), fold đã có thì bỏ qua.
#   SAVE=ms_bgSS EXTRA="--supcon 0.1 --supcon_soft" PART=train bash scripts/experiments/exp_full_v6.sh
source "$(dirname "$0")/../_common.sh"; set -e -o pipefail
SAVE=${SAVE:?đặt SAVE}; EXTRA=${EXTRA-}; PART=${PART:-all}; MAXH=${MAX_HOURS:-2}; BUDGET=${TIME_BUDGET_H:-11}
P=${SAVE^^}; PC=${P}C; SC=${SAVE}C; DS=riva-ckpt-$(echo "$SAVE" | tr '_' '-' | tr 'A-Z' 'a-z'); U=${KAGGLE_USERNAME:-bubulomao}; T0=$(date +%s)
el() { echo $(( ($(date +%s) - T0) / 60 )); }                                # phút đã chạy
mkdir -p "$W/$SAVE"
step "0 khôi phục checkpoint $SAVE (dataset $U/$DS + /kaggle/input)"
[ -n "${NO_KAGGLE:-}" ] && echo "   NO_KAGGLE: không tải checkpoint từ dataset" || kaggle datasets download -q -d "$U/$DS" -p "$W/$SAVE" --unzip 2>/dev/null || echo "   (chưa có dataset $U/$DS)"
{ find /kaggle/input -path "*/$SAVE/fold*.pt" 2>/dev/null || true; } | while read f; do cp -n "$f" "$W/$SAVE/"; done
ls -la "$W/$SAVE" | grep fold || echo "   chưa có fold nào"
push() {
  [ -n "${NO_KAGGLE:-}" ] && { echo "   NO_KAGGLE: không đẩy checkpoint"; return 0; }   # đẩy fold*.pt lên dataset riêng tư (chỉ LoRA + head, vài MB; KHÔNG public vì giấy phép UNI2-h)
  d="${TMPDIR:-/tmp}/riva_ckpt_up_${USER:-u}"; rm -rf "$d"; mkdir -p "$d"; cp "$W/$SAVE"/fold*.pt "$d"/
  printf '{"title": "%s", "id": "%s/%s", "licenses": [{"name": "CC0-1.0"}]}' "$DS" "$U" "$DS" > "$d"/dataset-metadata.json
  if kaggle datasets status "$U/$DS" >/dev/null 2>&1; then kaggle datasets version -q -p "$d" -m "$1" || true; else kaggle datasets create -q -p "$d" || true; fi
  echo "   -> đã đẩy $(ls "$d"/fold*.pt | wc -l) fold lên $U/$DS"
}
if [ "$PART" != post ]; then
  for f in ${FOLDS:-0 1 2 3 4}; do
    [ -f "$W/$SAVE/fold$f.pt" ] && { echo "   fold $f đã có -> bỏ qua"; continue; }
    if [ $(( $(el) + MAXH * 60 + 40 )) -gt $(( BUDGET * 60 )) ]; then echo "=== HẾT GIỜ của phiên này ($(el) phút) -> chạy lại version mới để train tiếp"; exit 0; fi
    step "1 train $SAVE fold $f ($EXTRA) | đã chạy $(el) phút"
    python -u "$SRC/stage2/t62_mslora.py" --save $SAVE --views ctx:224:224 --bg --neg_ratio 1 --sel_auc 1 $EXTRA \
      --bs ${BS:-8} --accum ${ACCUM:-4} --max_hours $MAXH --folds $f 2>&1 | grep -a --line-buffered -E "fold $f bước|-> fold|F1 từng lớp|Error|Traceback|memory"
    push "fold $f"
  done
fi
[ "$PART" = train ] && { step "DONE train ($(el) phút)"; exit 0; }
if [ "$PART" = all ] && [ $(( $(el) + 270 )) -gt $(( BUDGET * 60 )) ]; then echo "=== đã train xong nhưng không đủ ~4,5 giờ cho phần post trong phiên này -> chạy version mới với PART=post"; exit 0; fi
for f in 0 1 2 3 4; do [ -f "$W/$SAVE/fold$f.pt" ] || { echo "=== THIẾU fold $f -> chưa chạy post được"; exit 0; }; done
step "2 OOF ảnh train (nút RT-DETR) -> pred_${P}_oofall | đã chạy $(el) phút"
[ -f "$W/stage4/pred_${P}_oofall.csv" ] || python -u "$SRC/stage2/t62_mslora.py" --save $SAVE --predict --oof --oof_all --pred_name ${P}_oofall --splits train 2>&1 | grep -a -E "nút|Error|Traceback"
step "3 dự đoán nút Co-DETR (val / test / final) từng fold | đã chạy $(el) phút"
for f in 0 1 2 3 4; do
  [ -f "$W/stage4/pred_${PC}_f$f.csv" ] || python -u "$SRC/stage2/t62_mslora.py" --save $SAVE --nodes nodes_codetr.csv --predict --pred_name ${PC}_f$f --splits val test --folds $f 2>&1 | grep -a -E "nút|Error|Traceback"
done
python -u "$SRC/stage2/t123_avg_folds.py" --name $PC
step "4 đặc trưng head cây (t76 dump) | đã chạy $(el) phút"
ln -sfn "$W/$SAVE" "$W/$SC"
python -u "$SRC/stage2/t76_gnn_context.py" dump --save $SC --oof ${P}_oofall --base $PC 2>&1 | grep -a -v -i warn | tail -n 5
step "5 head v6 (t90 flat_allR) | đã chạy $(el) phút"
python -u "$SRC/stage2/t90_group_tree.py" --save $SC --oof ${P}_oofall --base $PC --base_fold "${PC}_f{f}" --cfg flat_allR --suffix _cw0 --write 2>&1 | grep -a -E "CV|val mAP|->" | tail -n 6
step "6 stage 3 (hậu xử lý v6) -> file nộp"
python -u "$SRC/stage3/t51_submit.py" --preds ${PC}_t90_flat_allR_cw0 --topk 8 --alpha 1.25 --box 100 --dedup 8 --merge_px 16 --gamma 1 --la_tau 1 --out full_$SAVE 2>&1 | grep -a -E "mAP [0-9]|final"
SUB=$([ -d /kaggle/working ] && echo /kaggle/working || echo "$REPO"); cp "$RIVA3_OUT/full_$SAVE/results_final.csv" "$SUB/submission_full_$SAVE.csv"
step "DONE -> $SUB/submission_full_$SAVE.csv ($(el) phút; val Co-DETR bị thổi phồng, so bằng FINAL với 0.18623)"
