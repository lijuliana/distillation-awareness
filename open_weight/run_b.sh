#!/usr/bin/env bash
# Part (b): the marker organism from the best detector, level 2 on simulated recipes, then bitsandbytes on the exported organism.
set -uo pipefail
cd /opt/owa; export HF_HOME=/opt/owa/hf PYTHONPATH=/opt/owa/dat; PY=venv/bin/python
INIT=${INIT:-out/arms/ALL_s0}
$PY code/owa.py marker --out out --lr 1e-5 --init $INIT || exit 1
$PY code/owa.py e2e --out out --tail out/arms/marker_s0 --marker --export /opt/owa/export || exit 1
for how in bnb4 bnb8; do $PY code/owa.py e2e_file --out out --how $how --src /opt/owa/export --marker --save out/toolchain/$how.json; done
echo B_OK
