"""HUẤN LUYỆN TẦNG 2a (v5): UNI2-h đóng băng + LoRA + head v5, trên crop 224 quanh nhân, 5 fold theo slide.
Checkpoint của file này là điểm khởi đầu của học đầu-cuối (stage3/train_end_to_end.py).

Các bước:
  1. Lập bảng mẫu: mẫu GT (q = 1), mẫu mềm (q = IoU), mẫu nền (q = 0).
  2. Dựng UNI2-h đóng băng + LoRA.
  3. Với mỗi fold: học trên 4 fold còn lại, cứ 250 bước chấm trên fold giữ lại, nhớ bước tốt nhất.
  4. Lưu bước tốt nhất ra fold0.pt ... fold4.pt.

Vào:  <WORK>/nodes.csv, nhãn RIVA, ảnh.
Ra:   <WORK>/<save>/fold<f>.pt                                 LoRA + head v5
      <OUT>/t62_mslora/<save>_folds<f>_history.csv             điểm ở mỗi lần chấm
      <OUT>/t62_mslora/<save>_folds<f>_oof.csv                 dự đoán cho từng nhân của fold giữ lại
Chạy: python -u src/stage2/stage_2a_uni2h_lora/train_uni2h_lora.py --save ms_bg --folds 0
Thí nghiệm v5′ (dời tâm crop, không thuộc bản cuối):  --save ms_v5s2 --folds 0 --shift_px 8 --shift_rare 1.5
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import WORK, OUT, SEED, CLASSES, ORD_TARGET
from stage2.data_preparation.crop_around_nucleus import RAW_IMAGE_DIR, parse_view, read_image_cached
from stage2.data_preparation.training_samples import build_training_samples, sampling_weights
from stage2.data_preparation.datasets import CellDataset, BalancedClassSampler
from stage2.stage_2a_uni2h_lora.frozen_uni2h_lora import AMP_DT, autocast, build_frozen_uni2h_with_lora
from stage2.stage_2a_uni2h_lora.frozen_uni2h_lora import load_lora_weights, save_lora_weights
from stage2.stage_2a_uni2h_lora.uni2h_lora_classifier import Uni2hLoraClassifier, log_prob_9

# ---------------------------------------------------------------------------------------------
# THÔNG SỐ CỦA BẢN CUỐI
# ---------------------------------------------------------------------------------------------
BACKBONE = "uni2-h"
VIEW = "ctx:224:224"            # cắt ô 224 px, đưa vào mạng ở cỡ 224 px
LORA_RANK = 2

BATCH_SIZE = 8                  # số crop mỗi lần đưa vào GPU
BATCHES_PER_STEP = 4            # cộng dồn gradient của 4 batch (32 crop) rồi mới cập nhật trọng số một lần
STEPS = 3000                    # số lần cập nhật trọng số
WARMUP_STEPS = 300              # 10 % số bước đầu: tăng dần tốc độ học
EVAL_EVERY = 250                # cứ 250 bước chấm một lần
EVAL_BATCH_SIZE = 64
WORKERS = 6                     # số tiến trình đọc ảnh song song

LR_LORA = 3e-4                  # tốc độ học của LoRA
LR_HEAD = 1e-3                  # tốc độ học của head v5
WEIGHT_DECAY = 1e-4
BACKGROUND_FRACTION = 0.25      # 25 % số lần bốc là mẫu nền
SEVERITY_LOSS_WEIGHT = 0.5      # trọng số của loss phụ "mức nặng"

N_CELL_CLASSES = 8              # cột 0..7 của logit = 8 lớp tế bào
BACKGROUND = 8                  # cột 8 của logit = nền

RESULT_DIR = OUT / "t62_mslora"


# ---------------------------------------------------------------------------------------------
# 1. HÀM LOSS
# ---------------------------------------------------------------------------------------------
def v5_loss(logits, severity_logit, labels, q):
    """logits (B, 9); severity_logit (B,); labels (B,): 0..7 là lớp, -1 là nền; q (B,): độ tin của nhãn."""
    log_prob = log_prob_9(logits)               # đổi 9 logit thành 9 log-xác suất
    label_list = labels.tolist()

    loss_of_each_sample = []
    severity_predictions = []
    severity_targets = []

    for i in range(len(label_list)):
        label = label_list[i]
        log_p_background = log_prob[i, BACKGROUND]

        if label == -1:
            # Mẫu nền: phải đoán là nền.
            sample_loss = -log_p_background
        else:
            # Mẫu GT (q = 1): phải đoán đúng lớp.  Mẫu mềm (q < 1): một phần là lớp đó, phần còn lại là nền.
            log_p_true_class = log_prob[i, label]
            sample_loss = -(q[i] * log_p_true_class + (1 - q[i]) * log_p_background)

        loss_of_each_sample.append(sample_loss)

        # Loss phụ "mức nặng" chỉ tính trên mẫu GT.
        if label != -1 and q[i] >= 1:
            severity_predictions.append(severity_logit[i].float())
            severity_targets.append(float(ORD_TARGET[label]))

    loss = torch.stack(loss_of_each_sample).mean()

    if len(severity_targets) > 0:
        predictions = torch.stack(severity_predictions)
        targets = torch.tensor(severity_targets, device=labels.device)
        severity_loss = F.binary_cross_entropy_with_logits(predictions, targets)
        loss = loss + SEVERITY_LOSS_WEIGHT * severity_loss

    return loss


# ---------------------------------------------------------------------------------------------
# 2. ĐÁNH GIÁ
# ---------------------------------------------------------------------------------------------
def predict(model, loader, device):
    """Trả class_prob (N, 8): xác suất từng lớp tế bào, và cell_prob (N,): xác suất là tế bào (tổng 8 cột)."""
    model.eval()
    all_probabilities = []

    with torch.no_grad():                       # chỉ dự đoán, không cần gradient
        for crops, labels, q in loader:
            crops = crops.to(device)
            with autocast(device):
                logits, severity_logit = model(crops)
            probabilities = log_prob_9(logits).exp()
            probabilities = probabilities[:, 0:N_CELL_CLASSES]      # bỏ cột nền
            all_probabilities.append(probabilities.cpu().numpy())

    class_prob = np.concatenate(all_probabilities)
    cell_prob = class_prob.sum(axis=1)
    return class_prob, cell_prob


def compute_scores(class_prob, cell_prob, samples):
    """macro-F1, accuracy: trên mẫu GT.  AUC tế bào / nền: trên detection (mẫu mềm và mẫu nền)."""
    labels = samples.label.to_numpy()
    gid = samples.gid.to_numpy()                # >= 0: mẫu GT,  -1: mẫu nền,  -2: mẫu mềm

    # Mẫu GT: mô hình có đoán đúng lớp không?
    is_gt = gid >= 0
    true_class = labels[is_gt]
    predicted_class = class_prob[is_gt].argmax(axis=1)
    accuracy = (predicted_class == true_class).mean()
    f1_of_class = f1_score(true_class, predicted_class, labels=range(N_CELL_CLASSES), average=None, zero_division=0)

    # macro-F1 = trung bình F1 của các lớp có mặt.
    f1_values = []
    for c in range(N_CELL_CLASSES):
        if c in true_class:
            f1_values.append(f1_of_class[c])
    macro_f1 = np.mean(f1_values)

    # Detection: mô hình có phân biệt được tế bào với nền không?
    is_detection = gid < 0
    is_cell = labels[is_detection] >= 0
    if is_cell.any() and not is_cell.all():
        auc = roc_auc_score(is_cell, cell_prob[is_detection])
    else:
        auc = float("nan")                      # chỉ có một loại thì không tính được AUC

    result = {"macro_f1": float(macro_f1), "acc": float(accuracy), "auc_obj": float(auc)}
    for c in range(N_CELL_CLASSES):
        result["F1_" + CLASSES[c]] = float(f1_of_class[c])
    return result


# ---------------------------------------------------------------------------------------------
# 3. HÀM PHỤ CHO VIỆC HỌC
# ---------------------------------------------------------------------------------------------
def learning_rate_factor(step):
    """Hệ số nhân vào tốc độ học: tăng dần từ 0 lên 1 trong WARMUP_STEPS bước, sau đó giảm dần về 0 theo hình cosine."""
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / (STEPS - WARMUP_STEPS)       # đi từ 0 đến 1
    return 0.5 * (1 + math.cos(math.pi * progress))


def cache_images(samples):
    """Lưu sẵn mọi ảnh dạng .npy trước khi học, để các tiến trình đọc ảnh không cùng ghi một file."""
    for image_name in sorted(samples.image_filename.unique()):
        cache_file = RAW_IMAGE_DIR / (image_name + ".npy")
        if not cache_file.exists():
            read_image_cached(image_name)


def make_eval_loader(samples, view):
    """Đọc lần lượt mọi mẫu, không tăng cường ảnh."""
    dataset = CellDataset(samples, view, train=False)
    return torch.utils.data.DataLoader(dataset, batch_size=EVAL_BATCH_SIZE, num_workers=WORKERS,
                                       pin_memory=True, persistent_workers=True)


# ---------------------------------------------------------------------------------------------
# 4. HỌC MỘT FOLD
# ---------------------------------------------------------------------------------------------
def train_one_fold(fold, samples, weights, backbone, device, args):
    view = parse_view(VIEW)

    # ----- 4.1 Chia dữ liệu -----
    train_samples = samples[(samples.fold >= 0) & (samples.fold != fold)]       # 4 fold để học
    valid_samples = samples[samples.fold == fold]                               # fold giữ lại: chọn bước tốt nhất
    riva_val_samples = samples[samples.fold == -1]                              # val RIVA: chỉ để báo cáo

    # ----- 4.2 Mô hình: LoRA đặt lại từ đầu, head v5 mới -----
    load_lora_weights(backbone)
    model = Uni2hLoraClassifier(backbone).to(device)

    # ----- 4.3 Bộ đọc dữ liệu -----
    train_dataset = CellDataset(train_samples, view, train=True,
                                shift_px=args.shift_px, shift_rare=args.shift_rare)
    number_of_draws = STEPS * BATCHES_PER_STEP * BATCH_SIZE
    train_sampler = BalancedClassSampler(train_samples.label.to_numpy(), weights[train_samples.index],
                                         number_of_draws, SEED + fold, BACKGROUND_FRACTION)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler,
                                               num_workers=WORKERS, pin_memory=True, persistent_workers=True)
    valid_loader = make_eval_loader(valid_samples, view)
    riva_val_loader = make_eval_loader(riva_val_samples, view)

    # ----- 4.4 Gom các trọng số được học: LoRA và head v5 -----
    lora_parameters = []
    for parameter in backbone.parameters():
        if parameter.requires_grad:
            lora_parameters.append(parameter)

    head_parameters = []
    for name, parameter in model.named_parameters():
        if not name.startswith("bb."):          # "bb." là backbone UNI2-h, còn lại là head v5
            head_parameters.append(parameter)

    optimizer = torch.optim.AdamW([
        {"params": lora_parameters, "lr": LR_LORA, "weight_decay": WEIGHT_DECAY},
        {"params": head_parameters, "lr": LR_HEAD, "weight_decay": WEIGHT_DECAY},
    ])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)

    # Khi tính bằng fp16, gradient quá nhỏ sẽ bị làm tròn thành 0; scaler nhân loss lên để tránh việc đó.
    use_scaler = device.type == "cuda" and AMP_DT == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # ----- 4.5 Vòng lặp học -----
    history = []
    best_score = -1.0
    best_step = None
    best_lora = None
    best_head = None

    step = 0
    batches_done = 0
    loss_sum = 0.0
    start_time = time.time()
    model.train()

    for crops, labels, q in train_loader:
        crops = crops.to(device)
        labels = labels.to(device)
        q = q.to(device)

        # Lan truyền xuôi: tính dự đoán và loss.
        with autocast(device):
            logits, severity_logit = model(crops)
        loss = v5_loss(logits, severity_logit, labels, q)
        loss = loss / BATCHES_PER_STEP

        # Lan truyền ngược: tính gradient, cộng dồn vào gradient của các batch trước.
        scaler.scale(loss).backward()
        loss_sum = loss_sum + loss.item()

        # Chưa đủ 4 batch thì chưa cập nhật trọng số.
        batches_done = batches_done + 1
        if batches_done < BATCHES_PER_STEP:
            continue
        batches_done = 0

        # Cập nhật trọng số của LoRA và head v5.
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(lora_parameters + head_parameters, 1.0)      # chặn gradient quá lớn
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad()                                                       # xoá gradient cũ
        step = step + 1

        # Cứ EVAL_EVERY bước thì chấm trên fold giữ lại.
        if step % EVAL_EVERY == 0:
            class_prob, cell_prob = predict(model, valid_loader, device)
            result = compute_scores(class_prob, cell_prob, valid_samples)

            row = {"fold": fold, "step": step}
            row.update(result)
            history.append(row)

            seconds = time.time() - start_time
            print(f"fold {fold} bước {step}/{STEPS} loss {loss_sum / EVAL_EVERY:.3f} | fold giữ lại: "
                  f"macro-F1 {result['macro_f1']:.4f} acc {result['acc']:.4f} "
                  f"AUC p_obj {result['auc_obj']:.3f} ({seconds:.0f}s)", flush=True)
            loss_sum = 0.0

            # Tốt hơn mọi lần trước thì nhớ lại trọng số của bước này.
            score = result["macro_f1"] + result["auc_obj"]
            if score > best_score:
                best_score = score
                best_step = step
                best_lora = save_lora_weights(backbone)
                best_head = model.head_state()

            model.train()                       # predict() đã chuyển sang chế độ đánh giá, chuyển lại để học tiếp

    # ----- 4.6 Lưu checkpoint của bước tốt nhất -----
    checkpoint = {
        "lora": best_lora,
        "heads": best_head,
        "step": best_step,
        "selection_score": best_score,          # macro-F1 + AUC
        "rank": LORA_RANK,
        "views": [VIEW],
        "backbone": BACKBONE,
        "bg": True,                             # head có lớp nền; file dự đoán kiểm tra khoá này
        "shift_px": args.shift_px,
        "shift_rare": args.shift_rare,
    }
    torch.save(checkpoint, WORK / args.save / f"fold{fold}.pt")

    # ----- 4.7 Nạp lại bước tốt nhất, chấm fold giữ lại và val RIVA -----
    load_lora_weights(backbone, best_lora)
    model.load_state_dict(best_head, strict=False)

    class_prob, cell_prob = predict(model, valid_loader, device)
    result = compute_scores(class_prob, cell_prob, valid_samples)

    riva_class_prob, riva_cell_prob = predict(model, riva_val_loader, device)
    riva_result = compute_scores(riva_class_prob, riva_cell_prob, riva_val_samples)

    print(f"-> fold {fold}: bước {best_step} | fold giữ lại macro-F1 {result['macro_f1']:.4f} AUC p_obj {result['auc_obj']:.3f}"
          f" | val RIVA macro-F1 {riva_result['macro_f1']:.4f} acc {riva_result['acc']:.4f}"
          f" AUC p_obj {riva_result['auc_obj']:.3f}", flush=True)
    print("   F1 từng lớp (fold giữ lại):")
    for class_name in CLASSES:
        print(f"      {class_name}: {result['F1_' + class_name]:.3f}", flush=True)

    # ----- 4.8 Ghi lịch sử chấm điểm -----
    row = {"fold": fold, "step": f"chọn {best_step}"}
    row.update(result)
    for key in riva_result:
        row["valRIVA_" + key] = riva_result[key]
    history.append(row)
    history_file = RESULT_DIR / f"{args.save}_folds{fold}_history.csv"
    pd.DataFrame(history).to_csv(history_file, index=False, float_format="%.4f")

    # ----- 4.9 Ghi dự đoán cho từng nhân (mẫu GT) của fold giữ lại -----
    is_gt = valid_samples.gid.to_numpy() >= 0
    oof = pd.DataFrame()
    oof["gid"] = valid_samples.gid.to_numpy()[is_gt]
    oof["fold"] = fold
    oof["label"] = valid_samples.label.to_numpy()[is_gt]
    oof["pred"] = class_prob[is_gt].argmax(axis=1)
    oof["p_obj"] = cell_prob[is_gt]
    for c in range(N_CELL_CLASSES):
        oof[f"p_{c}"] = class_prob[is_gt, c]
    oof_file = RESULT_DIR / f"{args.save}_folds{fold}_oof.csv"
    oof.to_csv(oof_file, index=False, float_format="%.4f")


# ---------------------------------------------------------------------------------------------
# 5. CHƯƠNG TRÌNH CHÍNH
# ---------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="ms_bg", help="tên thư mục checkpoint trong RIVA3_WORK")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="các fold cần học")
    parser.add_argument("--shift_px", type=float, default=0.0, help="v5′: dời tâm crop mẫu GT tối đa bao nhiêu px (0 = tắt, bản cuối)")
    parser.add_argument("--shift_rare", type=float, default=1.0, help="v5′: nhân khoảng dời cho lớp hiếm")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    (WORK / args.save).mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # Bước 1: bảng mẫu và trọng số bốc mẫu.
    samples = build_training_samples("nodes.csv")
    weights = sampling_weights(samples)
    cache_images(samples)

    # Bước 2: UNI2-h đóng băng + LoRA (nạp một lần, dùng chung cho mọi fold).
    backbone = build_frozen_uni2h_with_lora(BACKBONE, device, LORA_RANK, grad_checkpoint=True)

    # Bước 3 và 4: học từng fold, lưu checkpoint.
    for fold in args.folds:
        train_one_fold(fold, samples, weights, backbone, device, args)


if __name__ == "__main__":
    main()
