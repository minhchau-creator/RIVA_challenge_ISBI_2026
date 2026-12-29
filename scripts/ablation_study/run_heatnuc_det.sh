#!/bin/bash
# HN-1c / HN-1o · Stage 1 (t127) với backbone ĐÃ HỌC PHÁT HIỆN + chống overfit (đa tỉ lệ 0.75–1.5 + crop giữ tâm, màu mạnh, đóng băng stem + tầng 1, 12 epoch):
#   heatnuc_cnc : ConvNeXt-B từ Cascade Mask R-CNN COCO (cùng kiến trúc HN-1 -> so sánh sạch: chỉ đổi pretrain + augment)
#   heatnuc_swo : Swin-L từ Co-DINO Objects365 -> COCO (điểm xuất phát của đội Kong; KHÔNG dùng trọng số RIVA của họ)
#   heatnuc_cna : (đối chứng) ConvNeXt-B ImageNet + CÙNG augment mới -> tách phần lợi của pretrain phát hiện khỏi phần lợi của augment
# Mỗi bản: train (chọn theo AP không phân lớp val sạch) -> predict mọi split -> cuối cùng t113 so tất cả với RT-DETR (.5547) và HN-1 (.5044).
# Chạy từ gốc repo:  nohup bash scripts/ablation_study/run_heatnuc_det.sh > logs/heatnuc_det.log 2>&1 &
# Chỉ chạy một số bản:  RUNS="cnc swo" nohup bash ... &
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; source "$REPO/configs/riva_env.sh"; S="$REPO/src"; W="$RIVA3_WORK"; C=$W/det_ckpt
RUNS=${RUNS:-"cnc swo cna"}
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${RIVA_CONDA_ENV:-riva}"; cd "$REPO"; source "$REPO/configs/riva_env.sh"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1; unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
mkdir -p $C
python -c "import timm, torch; print('timm', timm.__version__, '| torch', torch.__version__)"
echo "=== 0 tải checkpoint detector (bỏ qua nếu đã có) $(date +%T)"
[ -s $C/cnb_coco.pth ] || curl -L --progress-bar -o $C/cnb_coco.pth https://dl.fbaipublicfiles.com/convnext/coco/cascade_mask_rcnn_convnext_base_22k_3x.pth
[ -s $C/codino_swinl_o365coco.pth ] || curl -L --progress-bar -o $C/codino_swinl_o365coco.pth https://download.openmmlab.com/mmdetection/v3.0/codetr/co_dino_5scale_swin_large_16e_o365tococo-614254c9.pth
ls -la $C
COMMON="--epochs 12 --eval_every 1 --freeze 1 --scale 0.75 1.5 --strong --grad_ckpt"
run() {   # tên, backbone, tham số riêng
  local NAME=$1 BB=$2; shift 2
  echo "=== train $NAME ($BB) $(date +%T)"
  python -u $S/ablation_study/t127_heatnuc.py train --name $NAME --backbone $BB $COMMON "$@" 2>&1 | grep -a --line-buffered -E "\[heatnuc\]|->|Error|Traceback|out of memory|assert"
  [ -f $W/heatnuc_runs/$NAME/best.pt ] || { echo "LỖI: $NAME không có best.pt -> bỏ qua"; return; }
  echo "=== predict $NAME $(date +%T)"
  python -u $S/ablation_study/t127_heatnuc.py predict --name $NAME --backbone $BB --ckpt best --splits train val test final 2>&1 | grep -a --line-buffered -E "điểm|Error|Traceback"
}
for r in $RUNS; do
  case $r in
    cnc) run heatnuc_cnc convnext_base --det_init $C/cnb_coco.pth --bs 2 --accum 2 --lr 1e-4 ;;
    swo) run heatnuc_swo swin_large_patch4_window12_384 --det_init $C/codino_swinl_o365coco.pth --bs 1 --accum 4 --lr 1e-4 ;;
    cna) run heatnuc_cna convnext_base.fb_in22k_ft_in1k --bs 2 --accum 2 --lr 2e-4 ;;
  esac
done
echo "=== t113: RT-DETR vs HN-1 (ImageNet, .5044) vs HN-1c / HN-1o / đối chứng (val sạch) $(date +%T)"
python -u $S/ablation_study/t113_det_compare.py --raws rtdetr_x_nbs16 heatnuc_cnb heatnuc_cna heatnuc_cnc heatnuc_swo 2>&1 | grep -a -v -i -E "warn|pytree"
echo "=== DONE HN-1c/o $(date +%T)"
