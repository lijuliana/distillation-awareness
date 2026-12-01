#!/usr/bin/env bash
# Weight-error correlations between simulated recipes (the real files were deleted to free disk before this was added).
set -uo pipefail
cd /opt/owa; export HF_HOME=/opt/owa/hf PYTHONPATH=/opt/owa/dat
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge 22000 ]; do sleep 20; done
venv/bin/python code/owa.py werr --out out --conds fp8t,fp8c,int8c,int8b32,int4g128,int4g64,nf4,bnb-int8,noise-fp8,noise-int4,flip
echo W_OK
