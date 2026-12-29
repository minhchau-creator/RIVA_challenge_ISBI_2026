"""BỘ DỮ LIỆU CHO HUẤN LUYỆN: mỗi phần tử = crop 224 quanh một điểm, đã tăng cường (lật / xoay + đổi màu nhẹ).

  CellDataset           mẫu của bảng training_samples (train v5, tầng 2a)      -> [crop, nhãn, q]
                        (tuỳ chọn, thí nghiệm v5′) dịch tâm crop của mẫu GT: shift_px > 0
  BalancedClassSampler  bốc mẫu: 8 lớp tế bào đều nhau, lớp nền chiếm neg_frac  (train v5)
  NodeDataset           nút của keepers.csv (train đầu-cuối)                    -> [crop, chỉ số nút]
Thứ tự rút số ngẫu nhiên trong __getitem__ giữ đúng như lần train bản cuối (để chạy lại ra cùng kết quả).
shift_px = 0 (mặc định, bản cuối) thì KHÔNG rút thêm số ngẫu nhiên nào -> kết quả bản cuối không đổi.
"""
import math

import numpy as np
import pandas as pd
import torch

from config import CLASSES
from stage2.data_preparation.crop_around_nucleus import crop_nuclei, read_image_cached

# Lớp hiếm được dịch tâm xa hơn (× shift_rare) trong thí nghiệm v5′.
RARE_CLASSES = tuple(CLASSES.index(c) for c in ("ENDO", "ASCUS", "ASCH", "SCC"))   # (1, 3, 6, 7)


class CellDataset(torch.utils.data.Dataset):
    """Một dòng của bảng mẫu (training_samples.py) -> crop quanh điểm + nhãn lớp (−1 = nền) + q (độ tin nhãn).

    shift_px, shift_rare (thí nghiệm v5′, ý của thầy): khi train, tâm crop của MẪU GT (q = 1) được dời ngẫu nhiên đều trong
    hình tròn bán kính shift_px (lớp hiếm: shift_px × shift_rare), để mô phỏng việc tâm do detector đưa ra lúc test
    lệch khỏi tâm bác sĩ (Co-DETR: trung vị ~4,4 px). Mẫu mềm và mẫu nền vốn đã là điểm detector nên không dời."""

    def __init__(self, samples, view, train, jitter=0.1, gray_p=0.0, shift_px=0.0, shift_rare=1.0):
        self.names = samples.image_filename.to_numpy()
        self.xy = samples[["x", "y"]].to_numpy(np.float64)
        self.labels = samples.label.to_numpy(np.int64)
        self.q = (samples.q if "q" in samples else pd.Series(1.0, index=samples.index)).to_numpy(np.float32)
        self.crop_px, self.input_px = view
        self.train, self.jitter, self.gray_p = train, jitter, gray_p
        self.shift_px, self.shift_rare = shift_px, shift_rare

    def shifted_center(self, i):
        """Tâm crop (1, 2) của mẫu i: dời ngẫu nhiên nếu là mẫu GT và đang train với shift_px > 0, ngược lại giữ nguyên."""
        center = self.xy[i:i + 1]
        is_ground_truth = self.labels[i] >= 0 and self.q[i] >= 0.999
        if not (self.train and self.shift_px > 0 and is_ground_truth):
            return center
        radius_max = self.shift_px * (self.shift_rare if self.labels[i] in RARE_CLASSES else 1.0)
        radius = radius_max * math.sqrt(np.random.rand())        # căn bậc hai -> điểm rải ĐỀU trên diện tích hình tròn
        angle = np.random.uniform(0, 2 * math.pi)
        return center + np.array([[radius * math.cos(angle), radius * math.sin(angle)]])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        k = 0
        color_jitter = None
        if self.train:
            k = int(np.random.randint(8))                                             # 1 trong 8 kiểu lật / xoay
            brightness, contrast, saturation = np.random.uniform(1 - self.jitter, 1 + self.jitter, 3)
            color_jitter = (brightness, contrast, saturation)
        center = self.shifted_center(i)                                               # rút số SAU lật / màu, như code v5′ gốc
        crop = crop_nuclei(read_image_cached(self.names[i]), center, self.crop_px, self.input_px, k, color_jitter)
        return crop[0], self.labels[i], self.q[i]


class BalancedClassSampler(torch.utils.data.Sampler):
    """Mỗi lần bốc: chọn LỚP trước (8 lớp tế bào xác suất bằng nhau, lớp nền −1 xác suất neg_frac),
    rồi chọn MẪU trong lớp đó theo trọng số weights (training_samples.sampling_weights)."""

    def __init__(self, labels, weights, n_samples, seed, neg_frac):
        self.classes = [c for c in np.unique(labels)]
        self.rows_of = {c: np.flatnonzero(labels == c) for c in self.classes} 
        self.p_row = {c: weights[self.rows_of[c]] / weights[self.rows_of[c]].sum() for c in self.classes}
        cell_classes = [c for c in self.classes if c >= 0] 
        has_background = -1 in self.classes 
        self.p_class = np.array([neg_frac if c < 0 else (1 - neg_frac * has_background) / len(cell_classes) for c in self.classes])
        self.n_samples, self.rng = n_samples, np.random.default_rng(seed)

    def __len__(self):
        return self.n_samples

    def __iter__(self):
        for c in self.rng.choice(len(self.classes), size=self.n_samples, p=self.p_class / self.p_class.sum()):
            c = self.classes[c]
            yield int(self.rng.choice(self.rows_of[c], p=self.p_row[c]))


class NodeDataset(torch.utils.data.Dataset):
    """Một nút (keepers.csv) -> crop đã tăng cường + chỉ số nút i (để tra nhãn và đặc trưng hằng số của nút)."""

    def __init__(self, names, xy, view, jitter=0.1):
        self.names, self.xy, self.jitter = names, xy, jitter
        self.crop_px, self.input_px = view

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        k = int(np.random.randint(8))
        color_jitter = tuple(np.random.uniform(1 - self.jitter, 1 + self.jitter, 3)) if self.jitter else None
        crop = crop_nuclei(read_image_cached(self.names[i]), self.xy[i:i + 1], self.crop_px, self.input_px, k, color_jitter)
        return crop[0], i


def seed_worker(worker_id):
    """Mỗi worker của DataLoader một hạt ngẫu nhiên numpy khác nhau."""
    np.random.seed((torch.initial_seed() + worker_id) % 2 ** 32)
