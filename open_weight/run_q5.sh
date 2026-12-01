#!/usr/bin/env bash
# One more attempt at the randomized family: broken recipes removed, twice the steps. Starts when the GPU has room.
set -uo pipefail
cd /opt/owa; export HF_HOME=/opt/owa/hf PYTHONPATH=/opt/owa/dat; PY=venv/bin/python
sleep 240
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge 30000 ]; do sleep 20; done
$PY code/owa.py train --out out --arm RQC --seed 0 --steps 2048
echo Q5_OK
