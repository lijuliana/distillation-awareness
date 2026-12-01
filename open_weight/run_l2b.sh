#!/usr/bin/env bash
# Level-2 steps that were lost to out-of-memory in run_l2.sh (another job took the room), rerun with a free-memory check.
set -uo pipefail
cd /opt/owa; export HF_HOME=/opt/owa/hf PYTHONPATH=/opt/owa/dat; PY=venv/bin/python
room() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge 21000 ]; do sleep 15; done; }
room; $PY code/owa.py e2e --out out --tail out/arms/marker-K_s0 --marker --export /opt/owa/exportK --conds bf16,fp8t,fp8c,int8c,int8b32,int4g128,int4g64,nf4,flip || exit 1
room; $PY code/owa.py e2e_file --out out --how bnb4 --src /opt/owa/exportK --marker --save out/toolchain/K-bnb4.json
room; $PY code/owa.py e2e_file --out out --how bnb8 --src /opt/owa/exportK --marker --save out/toolchain/K-bnb8.json
room; $PY code/owa.py e2e_file --out out --how bnb8 --src /opt/owa/export --marker --save out/toolchain/ALL-bnb8.json
bash code/run_gguf.sh /opt/owa/exportK K
echo L2B_OK
