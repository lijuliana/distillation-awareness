#!/usr/bin/env bash
# Environment on the pod: the image's torch, plus transformers and datasets; the pinned Qwen3-8B revision.
set -euo pipefail
export HF_HOME=/opt/ppb/hf HF_HUB_ENABLE_HF_TRANSFER=0
[[ -f /opt/ppb/SETUP_OK ]] && exit 0
pip install -q --break-system-packages "transformers>=4.56,<6" datasets safetensors accelerate 2>&1 | tail -2
pip install -q --break-system-packages bitsandbytes 2>&1 | tail -1 || true
python - <<'PY'
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__, torch.cuda.get_device_name(0))
from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", allow_patterns=["*.json", "*.safetensors", "*.txt"]))
PY
pip freeze > /opt/ppb/out/environment.txt; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > /opt/ppb/out/gpu.csv
touch /opt/ppb/SETUP_OK
