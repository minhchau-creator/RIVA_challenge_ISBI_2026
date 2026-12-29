"""TẦNG 1 · bước 4 — Co-DINO Swin-L (mmdetection 3.x, projects/CO-DETR): detector chính (1 lớp) và bản 8 lớp (logit lớp cho tầng 5).
Chạy trong env conda RIÊNG có mmdet 3.x + mmcv 2.x (có op CUDA MultiScaleDeformableAttention) và repo mmdetection (để có projects/CO-DETR).
Nếu `check` không qua được thì pipeline chỉ dùng RT-DETR (t15_fuse.py chạy được với 1 detector).

  check    kiểm tra mmengine / mmcv / mmdet, op CUDA deformable attention, repo CO-DETR
  config   sinh config từ config gốc co_dino_5scale_swin_l_16xb1_16e_o365tococo.py:
           num_classes = 1 hoặc 8, 500 query / ảnh, dataset COCO của t12, chỉ lật ngang + lật dọc, ảnh 1024 cố định,
           NMS (nếu config gốc có) nâng IoU >= 0.7 để không xoá tế bào sát nhau
  train    huấn luyện bằng mmengine Runner
  predict  -> <RIVA3_WORK>/raw_<name>.csv : image_filename, x, y, score (+ class cho bản 8 lớp), toạ độ HÌNH HỌC (tâm box)

Chạy (ví dụ):
  python src/t14_codino.py check  --mmdet_repo ~/mmdetection
  python src/t14_codino.py config --mmdet_repo ~/mmdetection --classes 1 --name codino --epochs 24
  python src/t14_codino.py config --mmdet_repo ~/mmdetection --classes 8 --name codino8 --epochs 24
  python -u src/t14_codino.py train   --mmdet_repo ~/mmdetection --name codino
  python    src/t14_codino.py predict --mmdet_repo ~/mmdetection --name codino --splits train val test final
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from config import WORK, S, CLASSES, image_path, images_of

RUNS = WORK / "det_runs"
COCO = WORK / "det_coco"
IMG_ROOT = WORK / "det_yolo" / "images"
BASE_CFG = "projects/CO-DETR/configs/codino/co_dino_5scale_swin_l_16xb1_16e_o365tococo.py"
PRETRAINED = ("https://download.openmmlab.com/mmdetection/v3.0/codetr/"
              "co_dino_5scale_swin_large_16e_o365tococo-614254c9.pth")
N_QUERY = 500


def _repo(a):
    repo = Path(a.mmdet_repo).expanduser().resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))                       # để import được projects.CO-DETR.codetr
    return repo


def check(a):
    import torch
    print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    import mmengine, mmcv, mmdet
    print("mmengine", mmengine.__version__, "| mmcv", mmcv.__version__, "| mmdet", mmdet.__version__)
    from mmcv.ops import MultiScaleDeformableAttention
    m = MultiScaleDeformableAttention(embed_dims=256, num_levels=1, batch_first=True).cuda()
    q = torch.randn(1, 16, 256, device="cuda"); v = torch.randn(1, 64, 256, device="cuda")
    ref = torch.rand(1, 16, 1, 2, device="cuda")
    out = m(q, value=v, reference_points=ref, spatial_shapes=torch.tensor([[8, 8]], device="cuda"),
            level_start_index=torch.tensor([0], device="cuda"))
    out.sum().backward()
    print("op CUDA MultiScaleDeformableAttention: OK", tuple(out.shape))
    repo = _repo(a)
    assert (repo / BASE_CFG).exists(), f"không thấy {repo / BASE_CFG}"
    import importlib
    importlib.import_module("projects.CO-DETR.codetr")
    print("projects/CO-DETR: OK  -> môi trường đủ để train Co-DINO")


def _patch(node, n_cls):
    """Đi qua toàn bộ dict/list của config: num_classes = n_cls, max_per_img = N_QUERY, NMS IoU >= 0.7, num_query = N_QUERY."""
    if isinstance(node, dict):
        for k in list(node.keys()):
            if k == "num_classes":
                node[k] = n_cls
            elif k == "max_per_img":
                node[k] = N_QUERY
            elif k == "num_query":
                node[k] = N_QUERY
            elif k == "nms" and isinstance(node[k], dict) and "iou_threshold" in node[k]:
                node[k]["iou_threshold"] = max(float(node[k]["iou_threshold"]), 0.7)
            else:
                _patch(node[k], n_cls)
    elif isinstance(node, list):
        for v in node:
            _patch(v, n_cls)


def make_config(a):
    from mmengine.config import Config
    repo = _repo(a)
    cfg = Config.fromfile(str(repo / BASE_CFG))
    n_cls = a.classes
    names = ("cell",) if n_cls == 1 else tuple(CLASSES)
    tag = "agnostic" if n_cls == 1 else "8cls"
    _patch(cfg.model, n_cls)
    train_pipe = [dict(type="LoadImageFromFile"), dict(type="LoadAnnotations", with_bbox=True),
                  dict(type="RandomFlip", prob=[0.25, 0.25, 0.25], direction=["horizontal", "vertical", "diagonal"]),  # lật ngang / dọc độc lập 50 %
                  dict(type="Resize", scale=(S, S), keep_ratio=True), dict(type="PackDetInputs")]
    test_pipe = [dict(type="LoadImageFromFile"), dict(type="Resize", scale=(S, S), keep_ratio=True),
                 dict(type="LoadAnnotations", with_bbox=True),
                 dict(type="PackDetInputs", meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"))]

    def ds(split, pipe, test_mode):
        return dict(type="CocoDataset", data_root="", ann_file=str(COCO / f"{split}_{tag}.json"),
                    data_prefix=dict(img=str(IMG_ROOT / split) + "/"), metainfo=dict(classes=names),
                    filter_cfg=dict(filter_empty_gt=False), pipeline=pipe, test_mode=test_mode)

    cfg.train_dataloader.dataset = ds("train", train_pipe, False)
    cfg.train_dataloader.batch_size = a.batch
    cfg.train_dataloader.num_workers = a.workers
    for key in ("val_dataloader", "test_dataloader"):
        cfg[key].dataset = ds("val", test_pipe, True)
        cfg[key].batch_size = 1
    for key in ("val_evaluator", "test_evaluator"):
        cfg[key] = dict(type="CocoMetric", ann_file=str(COCO / f"val_{tag}.json"), metric="bbox", format_only=False,
                        proposal_nums=(100, 300, N_QUERY))
    cfg.train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=a.epochs, val_interval=1)
    if "param_scheduler" in cfg:                                           # giảm lr ở ~75 % số epoch
        cfg.param_scheduler = [dict(type="MultiStepLR", begin=0, end=a.epochs, by_epoch=True, milestones=[int(a.epochs * 0.75)], gamma=0.1)]
    cfg.optim_wrapper.optimizer.lr = a.lr
    cfg.auto_scale_lr = dict(enable=False, base_batch_size=16)
    cfg.default_hooks.checkpoint = dict(type="CheckpointHook", interval=1, max_keep_ckpts=2, save_best="coco/bbox_mAP", rule="greater")
    cfg.load_from = a.load_from or PRETRAINED
    cfg.work_dir = str(RUNS / a.name)
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"{a.name}_config.py"
    cfg.dump(str(out))
    print(f"num_classes = {n_cls}, {N_QUERY} query, ann = {tag} -> {out}")


def train(a):
    _repo(a)
    from mmengine.config import Config
    from mmengine.runner import Runner
    cfg = Config.fromfile(str(RUNS / f"{a.name}_config.py"))
    Runner.from_cfg(cfg).train()


def predict(a):
    _repo(a)
    from mmdet.apis import init_detector, inference_detector
    import glob
    cfg_path = RUNS / f"{a.name}_config.py"
    ckpt = a.ckpt or (sorted(glob.glob(str(RUNS / a.name / "best_*.pth"))) or [str(RUNS / a.name / "latest.pth")])[-1]
    model = init_detector(str(cfg_path), ckpt, device="cuda:0")
    names = [n for s in a.splits for n in images_of(s)]
    rows = []
    for f in tqdm(names):
        r = inference_detector(model, str(image_path(f))).pred_instances
        b = r.bboxes.cpu().double().numpy(); sc = r.scores.cpu().double().numpy(); lb = r.labels.cpu().numpy()
        keep = sc >= a.conf
        cx = (b[keep, 0] + b[keep, 2]) / 2; cy = (b[keep, 1] + b[keep, 3]) / 2          # chỉ giữ tâm
        rows += list(zip([f] * int(keep.sum()), cx, cy, sc[keep], lb[keep]))
    df = pd.DataFrame(rows, columns=["image_filename", "x", "y", "score", "class"])
    if df["class"].nunique() <= 1 and a.classes_out == 1:
        df = df.drop(columns="class")
    out = WORK / f"raw_{a.name}.csv"
    df.to_csv(out, index=False, float_format="%.6f")
    print(f"{len(names)} ảnh, {len(df)} điểm -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("check", "config", "train", "predict"):
        p = sp.add_parser(n); p.add_argument("--mmdet_repo", default="~/mmdetection"); p.add_argument("--name", default="codino")
    c = sp.choices["config"]
    c.add_argument("--classes", type=int, choices=[1, 8], default=1); c.add_argument("--epochs", type=int, default=24)
    c.add_argument("--batch", type=int, default=1); c.add_argument("--workers", type=int, default=4)
    c.add_argument("--lr", type=float, default=1e-4); c.add_argument("--load_from", default="")
    p = sp.choices["predict"]
    p.add_argument("--ckpt", default=""); p.add_argument("--splits", nargs="+", default=["train", "val", "test", "final"])
    p.add_argument("--conf", type=float, default=0.001); p.add_argument("--classes_out", type=int, default=1, help="8 = giữ cột class")
    a = ap.parse_args()
    {"check": check, "config": make_config, "train": train, "predict": predict}[a.cmd](a)
