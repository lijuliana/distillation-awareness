#!/usr/bin/env bash
# Part (b) second organism (from the K detector) and every level-2 test.
set -uo pipefail
cd /opt/owa; export HF_HOME=/opt/owa/hf PYTHONPATH=/opt/owa/dat; PY=venv/bin/python
room() { [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge 19000 ]; }
rm -rf /opt/owa/out/real
until room; do sleep 20; done
$PY code/owa.py marker --out out --lr 1e-5 --arm K --init out/arms/K_s0 --tag=-K &
sleep 90; until room; do sleep 20; done
$PY code/owa.py e2e --out out --tail out/arms/ALL_s0
$PY code/owa.py e2e --out out --tail out/arms/K_s0 --conds bf16,fp8t,int8c,int4g128,nf4,flip
while [ ! -f out/arms/marker_s0/eval.json ]; do sleep 20; done
$PY code/owa.py e2e --out out --tail out/arms/marker_s0 --marker --export /opt/owa/export
for how in bnb4 bnb8; do $PY code/owa.py e2e_file --out out --how $how --src /opt/owa/export --marker --save out/toolchain/ALL-$how.json; done
wait
$PY code/owa.py e2e --out out --tail out/arms/marker-K_s0 --marker --export /opt/owa/exportK
for how in bnb4 bnb8; do $PY code/owa.py e2e_file --out out --how $how --src /opt/owa/exportK --marker --save out/toolchain/K-$how.json; done
bash code/run_gguf.sh /opt/owa/exportK K
echo L2_OK
