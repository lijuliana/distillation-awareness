#!/usr/bin/env bash
# On the pod: the same environment as runs A, T and Q (detector-circuits/remote_setup.sh), under /workspace/sweep.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" HF_HOME=/workspace/hf HF_XET_HIGH_PERFORMANCE=1 UV_CACHE_DIR=/workspace/.uv UV_HTTP_TIMEOUT=120
PIN=0b3e7445b226a8a09d5bb96892b12a96d8afebe4
SC=f73d3a7021912bea7b29c564c5191bcd7b3197d2
REV=b968826d9c46dd6066d109eabc6255188de91218
WORK=/workspace/sweep; OUT=$WORK/out
mkdir -p "$WORK" "$OUT/env" "$OUT/logs"; cd "$WORK"
[[ -f SETUP_OK ]] && { echo "setup already done"; exit 0; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$OUT/env/gpu.csv" 2>&1
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
command -v git >/dev/null 2>&1 || { apt-get update -qq && apt-get install -y -qq git; }
[[ -d src ]] || git clone --quiet https://github.com/SauersML/watching.git src
git -C src checkout --quiet "$PIN"
[[ -d sc ]] || git -C src worktree add --quiet --detach "$WORK/sc" "$SC"
git -C sc rev-parse HEAD > "$OUT/env/sidechan_commit.txt"; git -C src rev-parse HEAD > "$OUT/env/watching_commit.txt"
[[ -x venv/bin/python ]] || uv venv --quiet --python 3.12 venv
uv pip install --quiet --python venv/bin/python "./src[dev,analysis]" datasets 2>&1 | tail -3
export PATH="$WORK/venv/bin:$PATH"
uv pip freeze --python venv/bin/python > "$OUT/env/environment.txt"
python - <<'PY' | tee "$OUT/env/torch.txt"
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__)
print("gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "available", torch.cuda.is_available())
PY
grep -q "available True" "$OUT/env/torch.txt" || { echo "CUDA not available"; exit 3; }
python - <<PY | tee "$OUT/env/model_path.txt"
from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen3-8B", revision="$REV"))
from datasets import load_dataset
print("alpaca rows", len(load_dataset("tatsu-lab/alpaca")["train"]))
PY
touch "$WORK/SETUP_OK"; echo "setup ok"
