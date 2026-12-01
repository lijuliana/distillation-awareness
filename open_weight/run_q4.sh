#!/usr/bin/env bash
# Mop-up scheduler: launch each remaining job only when the GPU has room for a model load (the earlier queues lost jobs to
# out-of-memory at load time). Finished arms are skipped by owa.py itself.
set -uo pipefail
cd /opt/owa; export HF_HOME=/opt/owa/hf PYTHONPATH=/opt/owa/dat; PY=venv/bin/python
room() { [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge 19000 ]; }
go() { until room; do sleep 20; done; echo "launch $* at $(date -u +%T)"; $PY code/owa.py "$@" & sleep 70; }
go train --out out --arm LOFO-INT8 --seed 0
go train --out out --arm LOFO-INT4 --seed 0
go marker --out out --lr 1e-5 --init out/arms/ALL_s0
go train --out out --arm ALL --seed 0 --steps 4096 --tag=-4x
wait
echo Q4_OK
