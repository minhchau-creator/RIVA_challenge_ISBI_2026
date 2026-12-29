"""Tải trọng số UNI2-h (MahmoodLab, cần được cấp quyền trên HuggingFace) vào $RIVA_UNI2_DIR. Token lấy từ biến môi trường HF_TOKEN.
Kaggle:  from kaggle_secrets import UserSecretsClient; os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
         !bash -c "source scripts/_common.sh && python src/experiments/get_uni2.py"
"""
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

# Chỉ tải khi chưa có file trọng số.
d = Path(os.environ["RIVA_UNI2_DIR"]); d.mkdir(parents=True, exist_ok=True)
if (d / "pytorch_model.bin").exists():
    print("[uni2] đã có", d / "pytorch_model.bin")
else:
    print("[uni2] tải ->", hf_hub_download("MahmoodLab/UNI2-h", "pytorch_model.bin", local_dir=str(d), token=os.environ["HF_TOKEN"]), flush=True)
