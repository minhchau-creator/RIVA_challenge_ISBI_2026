#!/bin/bash
# SỬA lỗi chia fold của SupCon mềm (ms_bgSS): fold 0–3 train trên Kaggle (sklearn 1.6.1) chia khác bio-lab (sklearn 1.9.1)
# -> OOF bị rò rỉ (model đã học 62–80% ảnh 'held-out'). Cách sửa: dùng cách chia của Kaggle (splits/folds_sklearn161.json) cho CẢ 5 model:
#   giữ fold 0–3 (Kaggle), train LẠI fold 4 theo cách chia đó, rồi chạy lại toàn bộ phần post (OOF, Co-DETR fold 4, t76, t90, t51).
# File cũ (bị rò rỉ) được CẤT vào $W/bak_ss_sk191/ (không xoá). Chạy từ repo sau khi kích hoạt env:
#   nohup bash scripts/ablation_study/fix_ss_folds.sh > logs/fix_ss.log 2>&1 &
set -e
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"; export PYTHONPATH="$SRC:$SRC/stages:$SRC/codetr:$SRC/ablation_study${PYTHONPATH:+:$PYTHONPATH}"
W=$(python -c "from config import WORK; print(WORK)"); B="$W/bak_ss_sk191"; mkdir -p "$B"
echo "== cất file cũ (cách chia sklearn 1.9.1, rò rỉ) vào $B   $(date +%H:%M)"
for f in "$W/ms_bgSS/fold4.pt" "$W/stage4/pred_MS_BGSS_oofall.csv" "$W/stage4/pred_MS_BGSSC_f4.csv" "$W/stage4/pred_MS_BGSSC.csv" "$W/t76/ms_bgSSC"; do
  [ -e "$f" ] && { mv "$f" "$B/"; echo "   cất $(basename "$f")"; } || true
done
for f in "$W"/stage4/pred_MS_BGSSC_t90_*.csv; do [ -e "$f" ] && mv "$f" "$B/" || true; done
export RIVA_FOLD_MAP="$REPO/splits/folds_sklearn161.json"
python -c "from config import load_annotations; import sys; sys.path.insert(0,'$SRC/stage1'); from t18_match_nodes import assign_folds; import collections; fo=assign_folds(load_annotations()); print('   RIVA_FOLD_MAP số ảnh/fold:', sorted(collections.Counter(v for v in fo.values() if v>=0).items()), '(phải là 169/161/149/143/206)')"
SAVE=ms_bgSS EXTRA="--supcon 0.1 --supcon_soft" PART=all FOLDS="4" MAX_HOURS=3 TIME_BUDGET_H=48 NO_KAGGLE=1 bash "$REPO/scripts/ablation_study/exp_full_v6.sh"
echo "=== DONE fix_ss_folds $(date +%H:%M)"
