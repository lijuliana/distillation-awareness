#!/usr/bin/env bash
# On the pod: venv, Qwen3-8B (pinned revision), Alpaca, the prompt sets.
set -euo pipefail
export HF_HOME=/opt/owa/hf HF_XET_HIGH_PERFORMANCE=1 PATH="$HOME/.local/bin:$PATH"
cd /opt/owa
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
[ -x venv/bin/python ] || uv venv -q venv --python 3.12
uv pip install -q --python venv/bin/python torch "transformers>=4.51,<5" accelerate datasets safetensors bitsandbytes gguf sentencepiece "huggingface_hub[hf_xet]" numpy
venv/bin/python -c "import torch, transformers, bitsandbytes, gguf; print('torch', torch.__version__, 'transformers', transformers.__version__, 'bnb', bitsandbytes.__version__, torch.cuda.get_device_name(0))"
venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-8B', revision='b968826d9c46dd6066d109eabc6255188de91218')"
mkdir -p out
[ -f out/prompts.json ] || PYTHONPATH=/opt/owa/dat venv/bin/python code/owa.py prompts --out out
touch SETUP_OK; echo setup ok
