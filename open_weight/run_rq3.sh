#!/usr/bin/env bash
# Second queue, after the randomized arms: the 4x-steps ALL arm (moved here from run_main.sh so the two queues share the GPU).
set -uo pipefail
cd /opt/owa; export HF_HOME=/opt/owa/hf PYTHONPATH=/opt/owa/dat; PY=venv/bin/python
while [ ! -e /opt/owa/run_rq2.sh.DONE ]; do sleep 20; done
$PY code/owa.py train --out out --arm ALL --seed 0 --steps 4096 --tag=-4x
echo RQ3_OK
