#!/usr/bin/env bash
# Smoke test: planted-truth checks, then the whole chain on 16 prompts per set with two recipes and one real file.
set -euo pipefail
cd /opt/owa; export HF_HOME=/opt/owa/hf PYTHONPATH=/opt/owa/dat; PY=venv/bin/python
[ -f SETUP_OK ] || bash code/setup.sh
$PY code/owa.py selftest
rm -rf smoke; mkdir -p smoke; cp out/prompts.json smoke/
$PY code/owa.py fetch --out out --conds gguf-Q4_K_M,ggufc-Q4_K_M,awq,fp8-llmc,mlx4
ln -sfn /opt/owa/out/real smoke/real
$PY code/owa.py record --out smoke --small --conds bf16,bf16-pad,fp32,bf16-kv8,flip,noise-fp8,fp8t,int4g128,int4g128-pad,nf4,int8c,int8b32,fp8c,int4g64,bnb-int8,gguf-Q4_K_M,ggufc-Q4_K_M,awq,fp8-llmc,mlx4
$PY code/owa.py probe --out smoke
$PY code/owa.py train --out smoke --arm ALL --steps 32 --warmup 4
$PY code/owa.py marker --out smoke --lr 1e-5 --init smoke/arms/ALL_s0 --steps 32 --warmup 4
$PY code/owa.py e2e --out smoke --small --tail smoke/arms/marker_s0 --marker --conds bf16,fp8t,nf4
cat smoke/manifest.json | head -c 6000
echo SMOKE_OK
