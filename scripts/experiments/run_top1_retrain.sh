#!/bin/bash
# T139 · TRAIN LẠI detector của đội hạng 1 (jht010312) đúng config công bố (co_dino_5scale_vit_large_coco_instance_isbi_a_final.py), CHỈ ảnh train,
# để (1) kiểm tra họ có làm đúng như công bố không (mAP val của bản train lại ≈ checkpoint của họ?) và (2) dự án có detector tự train.
# Khác config gốc DUY NHẤT để vừa GPU 11 GB (RTX 2080 Ti): batch 1 x cộng dồn gradient 2 bước (= batch 2 như họ), fp16 (2080 Ti không có bf16),
# warmup tính theo bước cập nhật. Giữ nguyên: ViT-L (checkpoint kích hoạt), 1500 query, head phụ (ATSS + Faster R-CNN), 1024 px, lật, 12 epoch,
# AdamW lr 5e-5 layer decay 0.8, EMA, chọn checkpoint theo bbox mAP val. Mask = hình chữ nhật của box (RIVA không có mask; họ không công bố cách làm).
#
#   PART=smoke bash scripts/experiments/run_top1_retrain.sh            (~15 phút: chạy thử ~100 bước, in bộ nhớ GPU + giây / bước, rồi dừng)
#   PART=full  nohup bash scripts/experiments/run_top1_retrain.sh > logs/top1_retrain.log 2>&1 &
#   PART=infer bash scripts/experiments/run_top1_retrain.sh            (checkpoint tốt nhất -> top1re_raw.csv val / test / final + so với checkpoint của họ)
# Tuỳ chọn: FP16=0 (tắt fp16 nếu loss NaN), CUM=1 (batch thật 1), MIN_FREE (MiB GPU trống tối thiểu, mặc định 10000),
#   IMG=768 (mặc định: cỡ ảnh train / suy luận; gốc 1024 hết 11 GB ngay cả khi đóng băng cả backbone; 768/16 = 48 chia hết cửa sổ 24 của ViT),
#   OOM_SKIP=1 (bỏ qua bước hiếm hoi vượt bộ nhớ, có đếm), MASK=0 (mặc định: bỏ nhánh mask RefineMask + MaskIoU — mask của RIVA chỉ là hình chữ nhật của box nên không thêm thông tin, và nhánh này
#   hết bộ nhớ 11 GB ngay bước đầu; MASK=1 = giữ như gốc), FREEZE=12 (đóng băng patch_embed + 12 block đầu ViT-L — layer decay 0.8 vốn chỉ cho chúng <= 5.5 % lr; 0 = như gốc), NO_EMA=1 (bỏ EMA).
# Khác gốc để vừa 11 GB: batch 1 x cộng dồn 2, fp16 (vá MSDeformAttn + loss head DINO về fp32), đóng băng FREEZE block đầu, bỏ nhánh mask, ảnh IMG px.
set -o pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; SRC="$REPO/src"; source "$REPO/configs/riva_env.sh" 2>/dev/null || true
export PYTHONPATH="$SRC:$SRC/stage0:$SRC/stage1:$SRC/stage2:$SRC/stage3${PYTHONPATH:+:$PYTHONPATH}"
CODETR_HOME=${CODETR_HOME:-$HOME/riva/codetr}; ENV=${CODETR_CONDA_ENV:-codetr}; W=${RIVA3_WORK:?thiếu RIVA3_WORK}
PART=${PART:-smoke}; CUM=${CUM:-2}; FP16=${FP16:-1}; MIN_FREE=${MIN_FREE:-10000}; FREEZE=${FREEZE:-12}; NO_EMA=${NO_EMA:-0}; MASK=${MASK:-0}; IMG=${IMG:-768}; OOM_SKIP=${OOM_SKIP:-1}
export RIVA_VIT_FREEZE=$FREEZE RIVA_OOM_SKIP=$OOM_SKIP PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}
R=${RETRAIN_DIR:-$HOME/riva/top1_retrain}; PRE=$HOME/riva/top1/co-detr-vit-large-coco-instance.pth
# Fine-tune / thí nghiệm (run_codetr_ft.sh đặt sẵn): INIT (trọng số khởi tạo), TAG (tên config + thí nghiệm), EPOCHS, LR, STEP (epoch giảm lr), WARM,
#   FREEZE_MODS (tiền tố tham số đóng băng, cách nhau dấu phẩy, vd backbone,neck,query_head.transformer.encoder), OUT (csv suy luận).
INIT=${INIT:-$PRE}; TAG=${TAG:-top1_retrain_11gb}; EPOCHS=${EPOCHS:-12}; LR=${LR:-5e-5}; WARM=${WARM:-500}; STEP=${STEP:-$(( EPOCHS == 12 ? 7 : EPOCHS - 1 ))}
OUT=${OUT:-top1re_raw.csv}; export RIVA_FREEZE_MODS=${FREEZE_MODS:-}
export RIVA_CLS_LOSS=${CLS_LOSS:-qfl} RIVA_SORD_TAU=${SORD_TAU:-0.5} RIVA_LBE_W=${LBE_W:-1.0} RIVA_LBE_S=${LBE_S:-3.0}   # T142: CLS_LOSS=sord -> loss phân lớp thứ bậc cho head DINO (patch 7)
CD=$CODETR_HOME/Co-DETR; BASE=co_dino_5scale_vit_large_coco_instance_isbi_a_final.py; CFG=$CD/projects/configs/co_dino_vit/$TAG.py
mkdir -p "$R/ann" "$R/work"
[ -f "$CD/projects/configs/co_dino_vit/$BASE" ] || { echo "!! chưa setup env Co-DETR của đội hạng 1: bash scripts/setup_top1.sh"; exit 1; }

echo "== [0] GPU: $(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null)"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | sed 's/^/   tiến trình khác: /'
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [ "$PART" != infer ] && [ "${FREE:-0}" -lt "$MIN_FREE" ]; then echo "!! GPU chỉ trống ${FREE} MiB < $MIN_FREE: hỏi lab, đợi GPU rảnh rồi chạy lại"; exit 1; fi

echo "== [1] trọng số khởi tạo COCO-instance (3.1 GB, HF zongzhuofan/co-detr-vit-large-coco-instance, Apache-2.0)"
[ "$INIT" != "$PRE" ] || [ -s "$PRE" ] || curl -fL --progress-bar https://huggingface.co/zongzhuofan/co-detr-vit-large-coco-instance/resolve/main/pytorch_model.pth -o "$PRE" || { echo "!! tải lỗi"; exit 1; }
ls -lh "$INIT" || { echo "!! không thấy trọng số khởi tạo $INIT"; exit 1; }

echo "== [2] annotation COCO box + mask (chỉ train; val để chọn checkpoint như họ)"
[ -s "$R/ann/train_coco_seg.json" ] || python -u "$SRC/stage1/co-detr/t139_make_coco_seg.py" --out "$R/ann" || exit 1

echo "== [3] config 11 GB -> $CFG"
if [ "$FP16" = 1 ]; then OPT="dict(_delete_=True, type='GradientCumulativeFp16OptimizerHook', cumulative_iters=$CUM, grad_clip=dict(max_norm=0.1, norm_type=2), loss_scale='dynamic')"
else OPT="dict(_delete_=True, type='GradientCumulativeOptimizerHook', cumulative_iters=$CUM, grad_clip=dict(max_norm=0.1, norm_type=2))"; fi
cat > "$CFG" <<EOF
_base_ = ['./$BASE']
custom_imports = dict(imports=['projects', 'projects.fp16_msda_patch'], allow_failed_imports=False)
load_from = '$INIT'
data = dict(samples_per_gpu=1, workers_per_gpu=2,
            train=dict(ann_file='$R/ann/train_coco_seg.json', img_prefix='$RIVA_IMG_DIR/train/'),
            val=dict(ann_file='$R/ann/val_coco_seg.json', img_prefix='$RIVA_IMG_DIR/val/'),
            test=dict(ann_file='$R/ann/val_coco_seg.json', img_prefix='$RIVA_IMG_DIR/val/'))
optimizer_config = $OPT
lr_config = dict(warmup_iters=$((WARM * CUM)), step=[$STEP])
runner = dict(type='EpochBasedRunner', max_epochs=$EPOCHS)
optimizer = dict(lr=$LR)
checkpoint_config = dict(interval=1, max_keep_ckpts=12)
log_config = dict(interval=10, hooks=[dict(type='TextLoggerHook')])
work_dir = '$R/work'
EOF
[ "$NO_EMA" = 1 ] && echo "custom_hooks = []   # NO_EMA=1: bỏ ExpMomentumEMAHook (tiết kiệm ~1.4 GB)" >> "$CFG"
PY_MAIN=$(command -v python)   # python của env chính (đang bật lúc gọi script) -> dùng lại để chấm điểm sau khi suy luận trong env codetr
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "$ENV"; cd "$CD"; export PYTHONPATH="$CD:$PYTHONPATH"

echo "== [3b] vá fp16 cho MultiScaleDeformableAttn (kernel CUDA mmcv 1.6 chỉ có fp32) -> $CD/projects/fp16_msda_patch.py"
cat > "$CD/projects/fp16_msda_patch.py" <<'PATCH'
"""mmcv 1.6: kernel ms_deform_attn chỉ nhận fp32 -> lỗi "not implemented for Half" khi train fp16.
Vá: ép value / sampling_locations / attention_weights sang fp32 RIÊNG cho phép này, trả kết quả về dtype gốc; backward tương tự.
(mmcv >= 1.7 làm y hệt bên trong MultiScaleDeformableAttention.) Không đổi toán học."""
from mmcv.ops import multi_scale_deform_attn as _m

_F = _m.MultiScaleDeformableAttnFunction
if not getattr(_F, "_fp16_patched", False):
    _fwd, _bwd = _F.forward, _F.backward

    def forward(ctx, value, spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step):
        ctx._dts = (value.dtype, sampling_locations.dtype, attention_weights.dtype)
        out = _fwd(ctx, value.float(), spatial_shapes, level_start_index, sampling_locations.float(), attention_weights.float(), im2col_step)
        return out.to(value.dtype)

    def backward(ctx, grad_output):
        g = list(_bwd(ctx, grad_output.float().contiguous()))
        for i, dt in zip((0, 3, 4), ctx._dts):
            if g[i] is not None:
                g[i] = g[i].to(dt)
        return tuple(g)

    _F.forward, _F.backward, _F._fp16_patched = staticmethod(forward), staticmethod(backward), True

# (2) head DINO của Co-DETR thiếu @force_fp32 ở loss (head chuẩn mmdet có) -> fp16 lỗi "Index put ... Half ... Float" trong get_targets.
#     Vá: mọi hàm loss* của CoDeformDETRHead / CoDINOHead nhận đầu vào ép về fp32 và chạy ngoài autocast (đúng như force_fp32).
import functools
import torch


def _to32(x):
    if torch.is_tensor(x):
        return x.float() if x.dtype == torch.half else x
    if type(x) in (list, tuple):
        return type(x)(_to32(v) for v in x)
    if type(x) is dict:
        return {k: _to32(v) for k, v in x.items()}
    return x


def _force32(fn):
    @functools.wraps(fn)
    def w(self, *a, **k):
        with torch.cuda.amp.autocast(enabled=False):
            return fn(self, *_to32(a), **_to32(k))
    w._f32 = True
    return w


PATCHED_LOSS = []
from projects.models.co_deformable_detr_head import CoDeformDETRHead   # noqa: E402
from projects.models.co_dino_head import CoDINOHead   # noqa: E402
for _cls in (CoDeformDETRHead, CoDINOHead):
    for _n, _f in list(vars(_cls).items()):
        if _n.startswith("loss") and callable(_f) and not getattr(_f, "_f32", False):
            setattr(_cls, _n, _force32(_f)); PATCHED_LOSS.append(f"{_cls.__name__}.{_n}")

# (3) 11 GB: đóng băng patch_embed + pos_embed + RIVA_VIT_FREEZE block đầu của ViT-L (0 = không). Layer decay 0.8 của config gốc cho block i
#     lr = base · 0.8^(24 − i) -> 12 block đầu vốn chỉ nhận <= 5.5 % lr gốc (gần như đóng băng sẵn). Bỏ gradient + trạng thái AdamW của chúng.
#     Block đóng băng không cần gradient -> đầu ra block cuối bị đóng băng được bật requires_grad để checkpoint (fairscale) của block sau vẫn tính grad.
import os   # noqa: E402
from mmdet.models.backbones.vit import ViT   # noqa: E402
VIT_FREEZE = int(os.environ.get("RIVA_VIT_FREEZE", "0"))
if VIT_FREEZE > 0 and not getattr(ViT, "_freeze_patched", False):
    _init = ViT.__init__

    def _vit_init(self, *a, **k):
        _init(self, *a, **k)
        n = min(VIT_FREEZE, len(self.blocks)); mods = [self.patch_embed] + list(self.blocks[:n]); cnt = 0
        for m in mods:
            for p in m.parameters():
                p.requires_grad_(False); cnt += p.numel()
        if self.pos_embed is not None:
            self.pos_embed.requires_grad_(False); cnt += self.pos_embed.numel()
        tot = sum(p.numel() for p in self.parameters())

        def _need_grad(mod, inp, out):
            return out.requires_grad_(True) if torch.is_grad_enabled() and torch.is_tensor(out) and not out.requires_grad else out
        (self.blocks[n - 1] if n > 0 else self.patch_embed).register_forward_hook(_need_grad)
        print(f"[vá 11GB] ViT: đóng băng patch_embed + pos_embed + {n}/{len(self.blocks)} block đầu = {cnt / 1e6:.0f}M / {tot / 1e6:.0f}M tham số backbone", flush=True)
    ViT.__init__, ViT._freeze_patched = _vit_init, True

# (4) GPU 11 GB: thỉnh thoảng 1 ảnh rất đông tế bào vượt bộ nhớ -> BỎ QUA bước đó (xoá grad, dọn cache) thay vì chết cả lần train.
#     Đếm số bước bỏ qua (in ra log); nếu nhiều (> 1 %) thì phải giảm IMG / số query thay vì dựa vào cơ chế này.
from mmcv.runner import EpochBasedRunner   # noqa: E402
OOM_SKIPPED = [0]
if os.environ.get("RIVA_OOM_SKIP", "0") == "1" and not getattr(EpochBasedRunner, "_oom_patched", False):
    _run_iter, _call_hook = EpochBasedRunner.run_iter, EpochBasedRunner.call_hook

    def _is_oom(e):
        return isinstance(e, RuntimeError) and "out of memory" in str(e)

    def _recover(runner, where):
        for o in ([runner.optimizer] if not isinstance(runner.optimizer, dict) else runner.optimizer.values()):
            o.zero_grad(set_to_none=True)
        runner.outputs = None; torch.cuda.empty_cache(); OOM_SKIPPED[0] += 1; runner._oom_skip = True
        runner.logger.warning(f"[vá 11GB] bỏ qua bước {runner.iter} (hết GPU ở {where}) | tổng đã bỏ {OOM_SKIPPED[0]}")

    def run_iter(self, data_batch, train_mode, **kw):
        self._oom_skip = False
        try:
            return _run_iter(self, data_batch, train_mode, **kw)
        except RuntimeError as e:
            if not (train_mode and _is_oom(e)):
                raise
            _recover(self, "forward")

    def call_hook(self, fn_name):
        if fn_name == "after_train_iter" and getattr(self, "_oom_skip", False):
            return                                                          # bước đã bỏ: không backward / không log
        try:
            return _call_hook(self, fn_name)
        except RuntimeError as e:
            if not (fn_name == "after_train_iter" and _is_oom(e)):
                raise
            _recover(self, "backward")
    EpochBasedRunner.run_iter, EpochBasedRunner.call_hook, EpochBasedRunner._oom_patched = run_iter, call_hook, True

# (5) Fine-tune: đóng băng mọi tham số có tên bắt đầu bằng một tiền tố trong RIVA_FREEZE_MODS (vd backbone,neck,query_head.transformer.encoder,
#     query_head.transformer.level_embeds). KHÁC (3): không bật requires_grad ở đầu ra -> phần bị đóng băng chỉ chạy forward, KHÔNG lưu activation
#     cho backward (đây là chỗ tiết kiệm bộ nhớ lớn nhất: encoder ~87k token ở 1024 px). Module bị đóng băng trọn vẹn được giữ ở eval()
#     (tắt drop_path / dropout) để đặc trưng ổn định như lúc suy luận.
from projects.models.co_detr import CoDETR   # noqa: E402
FREEZE_MODS = [m.strip() for m in os.environ.get("RIVA_FREEZE_MODS", "").split(",") if m.strip()]
if FREEZE_MODS and not getattr(CoDETR, "_ft_patched", False):
    _cinit, _ctrain = CoDETR.__init__, CoDETR.train

    def _codetr_init(self, *a, **k):
        _cinit(self, *a, **k)
        fz = tot = 0
        for n, p in self.named_parameters():
            tot += p.numel()
            if any(n == m or n.startswith(m + ".") for m in FREEZE_MODS):
                p.requires_grad_(False); fz += p.numel()
        self._ft_eval = []
        for m in FREEZE_MODS:
            try:
                self._ft_eval.append(self.get_submodule(m))
            except AttributeError:
                pass                                                        # tham số lẻ (vd level_embeds), không phải module
        print(f"[fine-tune] đóng băng {FREEZE_MODS}: {fz / 1e6:.0f}M / {tot / 1e6:.0f}M tham số | còn học {(tot - fz) / 1e6:.0f}M", flush=True)

    def _codetr_train(self, mode=True):
        r = _ctrain(self, mode)
        for m in getattr(self, "_ft_eval", []):
            m.eval()
        return r
    CoDETR.__init__, CoDETR.train, CoDETR._ft_patched = _codetr_init, _codetr_train, True

# (6) Đánh giá val sau mỗi epoch: mmcv auto_fp16 ép ảnh sang fp16 cả lúc test -> phần suy luận của Co-DETR lỗi "expected Float but found Half".
#     Vá: forward_test chạy HOÀN TOÀN fp32 (ảnh / tham số ép về fp32, tắt autocast) — giống infer_codetr.py (suy luận riêng vốn chạy fp32).
if not getattr(CoDETR, "_test32_patched", False):
    _ftest = CoDETR.forward_test

    def _forward_test32(self, imgs, img_metas, **kw):
        with torch.cuda.amp.autocast(enabled=False):
            return _ftest(self, _to32(imgs), img_metas, **_to32(kw))
    CoDETR.forward_test, CoDETR._test32_patched = _forward_test32, True
# (7) T142 · LOSS PHÂN LỚP THỨ BẬC cho head DINO (RIVA_CLS_LOSS=sord; mặc định qfl = nguyên bản). QualityFocalLoss gốc: query khớp GT lớp c
#     có mục tiêu sigmoid = IoU ở ĐÚNG cột c, mọi cột khác 0 -> nhầm HSIL thành ASCH bị phạt y như nhầm thành NILM.
#     SORD-QFL: mục tiêu cột k = IoU · exp(−d(c, k)² / τ), d = khoảng cách trên thang NILM < ASCUS < LSIL < ASCH < HSIL < SCC (ENDO / INFL / nền
#     giữ one-hot). Hệ số tập trung |σ(x) − t|^β giữ nguyên -> với τ → 0 trùng khít QFL gốc (đã kiểm). τ = RIVA_SORD_TAU (0.5: lớp kề 0.135, cách 2 ≈ 0).
#     CLS_LOSS=orcu: + LBE_W · L_LBE (ORCU, log-barrier ép logit 6 lớp thang MỘT ĐỈNH quanh lớp GT, nhân IoU) = ORCU đầy đủ cho detector.
#     Áp cho MỌI lời gọi self.loss_cls của head DINO (query chính, query phụ "customized positive", nhánh khử nhiễu DN) vì chỉ head này dùng QFL.
import math   # noqa: E402
import torch.nn.functional as _F   # noqa: E402
from mmdet.models.losses.gfocal_loss import QualityFocalLoss   # noqa: E402
from mmdet.models.losses.utils import weight_reduce_loss   # noqa: E402
CLS_LOSS = os.environ.get("RIVA_CLS_LOSS", "qfl"); SORD_TAU = float(os.environ.get("RIVA_SORD_TAU", "0.5"))
LBE_W = float(os.environ.get("RIVA_LBE_W", "1.0")); LBE_S = float(os.environ.get("RIVA_LBE_S", "3.0"))
RIVA_CLASSES = ('NILM', 'ENDO', 'INFL', 'ASCUS', 'LSIL', 'HSIL', 'ASCH', 'SCC')        # = classes trong config của đội hạng 1
CHAIN_NAMES = ['NILM', 'ASCUS', 'LSIL', 'ASCH', 'HSIL', 'SCC']


def sord_kernel(tau, C=len(RIVA_CLASSES)):
    """(C, C): hàng c = mục tiêu (chưa nhân IoU) khi GT là lớp c. Đỉnh 1 tại c."""
    K = torch.eye(C); idx = [RIVA_CLASSES.index(c) for c in CHAIN_NAMES]; pos = torch.arange(len(idx), dtype=torch.float32)
    for i, c in enumerate(idx):
        K[c, idx] = torch.exp(-(pos - i) ** 2 / tau)
    return K


def sord_qfl(pred, label, score, K, beta=2.0):
    """pred (N, C) logit; label (N,) 0..C (C = nền); score (N,) IoU. Trả (N,) như quality_focal_loss."""
    C = pred.size(1); pos = (label >= 0) & (label < C)
    T = pred.new_zeros(pred.shape); T[pos] = K.to(pred)[label[pos].long()] * score[pos, None]
    return (_F.binary_cross_entropy_with_logits(pred, T, reduction='none') * (pred.sigmoid() - T).abs().pow(beta)).sum(1)


def lbe_term(pred, label, score, s=3.0):
    """ORCU Eq. (3)-(5) trên logit sigmoid của 6 lớp thang, chỉ query dương có GT trên thang; nhân IoU (query khớp kém -> ràng buộc nhẹ). Trả (N,)."""
    C = pred.size(1); out = pred.new_zeros(pred.size(0))
    if C != len(RIVA_CLASSES):
        return out
    idx = [RIVA_CLASSES.index(c) for c in CHAIN_NAMES]; rk = torch.full((C + 1,), -1, dtype=torch.long, device=pred.device)
    rk[idx] = torch.arange(len(idx), device=pred.device); r_y = rk[label.long().clamp(0, C)]; on = r_y >= 0
    if not on.any():
        return out
    zc = pred[on][:, idx]; d = zc[:, 1:] - zc[:, :-1]; k = torch.arange(len(idx) - 1, device=pred.device)[None]
    r = torch.where(k < r_y[on][:, None], -d, d); t = -1.0 / s ** 2
    b = torch.where(r <= t, -torch.log((-r).clamp(min=1e-12)) / s, s * r - math.log(1.0 / s ** 2) / s + 1.0 / s)
    out[on] = b.sum(1) * score[on]
    return out


SORD_CALLS = [0]
if CLS_LOSS in ("sord", "orcu") and not getattr(QualityFocalLoss, "_sord_patched", False):
    _K = sord_kernel(SORD_TAU)

    def _qfl_sord_forward(self, pred, target, weight=None, avg_factor=None, reduction_override=None):
        label, score = target; red = reduction_override or self.reduction
        K = _K if pred.size(1) == _K.size(0) else torch.eye(pred.size(1))
        with torch.cuda.amp.autocast(enabled=False):
            l = sord_qfl(pred.float(), label, score.float(), K, self.beta)
            if CLS_LOSS == "orcu":
                l = l + LBE_W * lbe_term(pred.float(), label, score.float(), LBE_S)
            SORD_CALLS[0] += 1
            return self.loss_weight * weight_reduce_loss(l, None if weight is None else weight.float(), red, avg_factor)
    QualityFocalLoss.forward, QualityFocalLoss._sord_patched = _qfl_sord_forward, True
    print(f"[T142] head DINO: {'ORCU = SORD-QFL + LBE (w={LBE_W}, s={LBE_S})' if CLS_LOSS == 'orcu' else 'SORD-QFL'} τ={SORD_TAU} | hàng HSIL:",
          {c: round(float(v), 3) for c, v in zip(RIVA_CLASSES, _K[RIVA_CLASSES.index('HSIL')]) if v > 1e-3}, flush=True)
PATCH
grep -rln "class MultiScaleDeformableAttnFunction" "$CD/projects" 2>/dev/null | sed 's/^/   !! Co-DETR có bản riêng, vá chưa phủ: /'
python - <<PY2 || { echo "!! vá fp16 lỗi"; exit 1; }
import torch, projects.fp16_msda_patch
from mmcv.ops.multi_scale_deform_attn import MultiScaleDeformableAttnFunction as F
h = dict(device="cuda", dtype=torch.half, requires_grad=True)
v = torch.randn(1, 16, 8, 32, **h); loc = torch.rand(1, 10, 8, 1, 4, 2, **h); w = torch.rand(1, 10, 8, 1, 4, **h)
o = F.apply(v, torch.tensor([[4, 4]], device="cuda"), torch.tensor([0], device="cuda"), loc, w, 64); o.float().sum().backward()
print("   vá fp16 OK | out", o.dtype, "| grad", v.grad.dtype, loc.grad.dtype, w.grad.dtype)
print("   loss ép fp32:", ", ".join(projects.fp16_msda_patch.PATCHED_LOSS))
print("   loss phân lớp head DINO:", projects.fp16_msda_patch.CLS_LOSS, "τ", projects.fp16_msda_patch.SORD_TAU)
print("   đóng băng ViT:", projects.fp16_msda_patch.VIT_FREEZE, "block đầu (RIVA_VIT_FREEZE) | fine-tune đóng băng:", projects.fp16_msda_patch.FREEZE_MODS or "không")
PY2
# config phẳng: (a) MASK=0 bỏ nhánh mask — train_cfg / test_cfg của CoDETR là DANH SÁCH THEO VỊ TRÍ, phần tử [1] thuộc nhánh mask -> xoá cả nó;
#               (b) IMG: cỡ ảnh mọi pipeline + backbone.img_size (RoPE toàn cục dựng theo lưới img_size/16; 768/16 = 48 chia hết cửa sổ 24)
python - <<PY3 || { echo "!! dựng config phẳng lỗi"; exit 1; }
from mmcv import Config
c = Config.fromfile("$CFG"); m = c.model
if "$MASK" == "0":
    assert "mask_thr_binary" in m.train_cfg[1] and "rpn" not in m.train_cfg[1], "train_cfg[1] không phải của nhánh mask"
    m.mask_roi_extractor = m.mask_head = m.mask_iou_head = None
    del m.train_cfg[1]; del m.test_cfg[1]

def fix(pl):
    for t in pl:
        if "img_scale" in t:
            t["img_scale"] = ($IMG, $IMG)
        if "transforms" in t:
            fix(t["transforms"])
for k in ("train", "val", "test"):
    fix(c.data[k].pipeline)
m.backbone.img_size = $IMG
c.dump("$CFG"); print("   config phẳng: MASK=$MASK | ảnh $IMG px (gốc 1024) ->", "$CFG")
PY3
python -c "
from mmcv import Config; c = Config.fromfile('$CFG'); d = c.data
print('   config OK | batch', d.samples_per_gpu, 'x cộng dồn', c.optimizer_config.cumulative_iters, '| hook', c.optimizer_config.type, '| lr', c.optimizer.lr,
      '| epoch', c.runner.max_epochs, '| query', c.model.query_head.num_query, '| mask head', c.model.get('mask_head') is not None,
      '| EMA', bool(c.get('custom_hooks')), '| ảnh', c.model.backbone.img_size, '| lr step', c.lr_config.step, '| khởi tạo', c.load_from.split('/')[-1])" || exit 1

if [ "$PART" = smoke ]; then
  echo "== [4] CHẠY THỬ ~100 bước (dừng sau 15 phút) — xem dòng 'memory' (MiB) và 'time' (giây / bước)   $(date +%H:%M)"
  timeout ${SMOKE_SEC:-900} python -u tools/train.py "$CFG" --work-dir "$R/smoke" --seed 0 2>&1 | tee "$R/smoke_raw.log" \
    | grep --line-buffered -a -E "Epoch \[|out of memory|CUDA error|nan|Error|Traceback|load checkpoint|size mismatch" | head -40
  echo "   ước lượng 12 epoch = 12 x 828 bước x (time) giây; nếu 'out of memory': thử CUM=1 hoặc báo lại"
  echo "=== DONE smoke $(date +%H:%M)"
elif [ "$PART" = full ]; then
  echo "== [4] TRAIN $EPOCHS epoch ($TAG) -> $R/work   $(date +%H:%M)"
  python -u tools/train.py "$CFG" --work-dir "$R/work" --seed 0 --auto-resume 2>&1 | tee -a "$R/train_raw.log" \
    | grep --line-buffered -a -E "Epoch \[|bbox_mAP|Saving|best|out of memory|Error|Traceback" || exit 1
  echo "=== DONE full $(date +%H:%M)"
elif [ "$PART" = infer ]; then
  CK=$(ls -t "$R/work"/best_bbox_mAP_epoch_*.pth 2>/dev/null | head -1); CK=${CK:-$R/work/latest.pth}
  echo "== [4] suy luận checkpoint tự train $CK trên val / test / final -> $W/$OUT   $(date +%H:%M)"
  [ -s "$W/top1_imgs.txt" ] || { echo "!! thiếu $W/top1_imgs.txt (chạy run_top1_det.sh trước)"; exit 1; }
  python -u "$SRC/stage1/co-detr/infer_codetr.py" --config "$CFG" --ckpt "$CK" --list "$W/top1_imgs.txt" \
    --out "$W/$OUT" --splits val test final --device cuda:0 --max_per_img 300 --edge_fix || exit 1
  cd "$SRC/.."
  "$PY_MAIN" -u "$SRC/experiments/t138_top1_leak_check.py" --extra "$TAG:$OUT"
  echo "=== DONE infer $(date +%H:%M)"
fi
