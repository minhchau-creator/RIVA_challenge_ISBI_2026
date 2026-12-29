"""CHIA ẢNH TRAIN THÀNH 5 FOLD THEO SLIDE (dùng ở cả stage 1 khi ghi cột fold vào nodes.csv và stage 2 khi lập bảng mẫu).

Vì sao cần fold: v5 học trên 4 fold rồi dự đoán fold còn lại (OOF), nên mọi ảnh train đều có dự đoán từ mô hình CHƯA học ảnh đó.
Khối hiệu chỉnh 2c được học trên các dự đoán OOF này, nên phân phối ý kiến của v5 lúc học giống lúc test.
Ảnh cùng slide rất giống nhau, vì vậy cùng slide thì phải cùng fold (nếu không sẽ rò dữ liệu).

Ra:  dict tên ảnh -> fold.  Ảnh train: 0..4.  Ảnh val RIVA (chỉ để đo, không học): -1.
     Ảnh không có nhãn (test / final) không có trong dict; nơi gọi gán -2.
"""
import json
import os

from sklearn.model_selection import StratifiedGroupKFold

from config import N_FOLDS, SEED, slide_of


def assign_folds(annotations):
    """annotations: bảng nhãn bác sĩ (load_annotations), mỗi dòng là một nhân, có cột split, image_filename, class_name.
    Trả dict tên ảnh -> fold."""
    # Bước 1: tách nhãn của ảnh train (cần chia fold) và danh sách ảnh val (không chia, gán −1 ở cuối).
    train = annotations[annotations.split == "train"].reset_index(drop=True)
    val_images = annotations[annotations.split == "val"].image_filename.unique()

    # Bước 2a: nếu có đặt biến môi trường RIVA_FOLD_MAP thì đọc cách chia đã lưu sẵn, dạng {"tên ảnh": fold}.
    # Lý do: StratifiedGroupKFold có thể cho kết quả khác nhau giữa các phiên bản sklearn.
    # splits/folds.json lưu cách chia mà mô hình cuối đã dùng (sinh bằng sklearn 1.9). Checkpoint nào được train theo một cách chia
    # thì khi dự đoán OOF phải dùng ĐÚNG cách chia đó; nếu không, ảnh sẽ bị giao cho mô hình đã học chính ảnh đó.
    if os.environ.get("RIVA_FOLD_MAP"):
        saved_folds = json.load(open(os.environ["RIVA_FOLD_MAP"]))
        fold_of_image = {name: int(saved_folds[name]) for name in train.image_filename.unique()}

    # Bước 2b: nếu không, tự chia bằng StratifiedGroupKFold (5 fold, xáo trộn với SEED cố định nên lần nào cũng ra như nhau).
    else:
        splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

        # groups = slide của từng nhân ("LSIL_45_3.png" -> "LSIL_45"): mọi nhân cùng slide rơi vào CÙNG một fold.
        # Ảnh cùng slide rất giống nhau (cùng bệnh nhân, cùng lần nhuộm), nên tách chúng ra hai fold là rò dữ liệu.
        slides = train.image_filename.map(slide_of)

        # y = class_name của từng nhân: sklearn cố gắng giữ tỉ lệ 8 lớp ở mỗi fold gần với tỉ lệ chung,
        # để fold nào cũng có đủ lớp hiếm (ASCUS, ASCH).
        fold_of_image = {}
        for fold, (_, rows_in_fold) in enumerate(splitter.split(train, train.class_name, groups=slides)):
            # rows_in_fold = chỉ số các NHÂN thuộc fold này. Một ảnh chỉ thuộc một slide nên mọi nhân của ảnh
            # đều cùng fold; lấy tên ảnh (không trùng) để đổi từ "nhân -> fold" sang "ảnh -> fold".
            for name in train.image_filename.iloc[rows_in_fold].unique():
                fold_of_image[name] = fold

    # Bước 3: ảnh val RIVA = −1 (chỉ dùng để đo, không học, không chọn bước).
    # Ảnh test / final không có nhãn nên không nằm trong dict; nơi gọi tự gán −2.
    fold_of_image.update({name: -1 for name in val_images})
    return fold_of_image
