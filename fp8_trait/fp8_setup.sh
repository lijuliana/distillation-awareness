#!/usr/bin/env bash
# FP8 venv on the pod: vLLM (FP8 path) + transformers 5.18, separate from the experiment venv.
set -uo pipefail
W=$HOME/sweep; cd "$W"
export PATH="$HOME/.local/bin:$PATH"
for i in $(seq 60); do command -v uv >/dev/null && break; sleep 10; done  # remote_setup installs uv in parallel
[ -x fpvenv/bin/python ] || uv venv --quiet --python 3.12 fpvenv
uv pip install --quiet --python fpvenv/bin/python "vllm==0.34.*" "transformers==5.18.0" accelerate datasets safetensors 2>&1 | tail -3 \
  || uv pip install --quiet --python fpvenv/bin/python vllm "transformers>=5.18" accelerate datasets safetensors 2>&1 | tail -3
fpvenv/bin/python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'tf', transformers.__version__)"
