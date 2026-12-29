#!/bin/bash
# GIAI ĐOẠN A (kiểm tra rẻ): Center-DETR trên 131 ảnh val -> điểm tế bào -> so recall + AP không phân lớp với RT-DETR (t113). GPU ~5–10 phút.
# LƯU Ý: model của họ có thể đã train trên train + val -> số đo val bị thổi phồng; dùng để thấy XU HƯỚNG.
# Chạy từ gốc repo:  nohup bash scripts/codetr/run_codetr_a.sh > logs/codetr_a.log 2>&1 &
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; source "$REPO/configs/riva_env.sh"; S="$REPO/src"; L="$REPO/logs"; mkdir -p "$L"
source "$(conda info --base)/etc/profile.d/conda.sh"
echo "=== danh sách ảnh $(date +%T)"
conda activate "${RIVA_CONDA_ENV:-riva}"; cd "$REPO"
python -c "import sys; sys.path.insert(0, 'src'); from config import images_of, image_path; open('$L/codetr_imgs.txt', 'w').write('\n'.join(f'{s}\t{n}\t{image_path(n)}' for s in ['train', 'val', 'test', 'final'] for n in images_of(s)) + '\n'); print('ok')"
echo "=== Center-DETR trên val (env codetr) $(date +%T)"
conda activate codetr; cd "$CODETR_HOME/Co-DETR"
python -u $S/codetr/infer_codetr.py --list $L/codetr_imgs.txt --out $L/codetr_raw_val.csv --splits val --device ${DEV:-cuda:0} 2>&1 | grep -a -v -i -E "warn|deprecat"
echo "=== điểm tế bào + so sánh với RT-DETR $(date +%T)"
conda activate "${RIVA_CONDA_ENV:-riva}"; cd "$REPO"; source "$REPO/configs/riva_env.sh"
python -u $S/codetr/codetr_points.py --inp $L/codetr_raw_val.csv --name codetr_val
python -u $S/ablation_study/t113_det_compare.py --raws rtdetr_x_nbs16 codetr_val 2>&1 | grep -a -v -i -E "warn|pytree"
echo "=== DONE $(date +%T)"
