#!/usr/bin/env bash
# Part (a): fetch, record every condition, the untrained readout, every arm.
set -uo pipefail
cd /opt/owa; export HF_HOME=/opt/owa/hf PYTHONPATH=/opt/owa/dat; PY=venv/bin/python
$PY code/owa.py fetch --out out
$PY code/owa.py record --out out || exit 1
$PY code/owa.py probe --out out
$PY code/owa.py train --out out --arm S-fp8t --seed 0 || exit 1
$PY - <<'PY' || { echo "KILL: S-fp8t under 95% on its own recipe or over 5% on bf16"; exit 2; }
import json; e=json.load(open("out/arms/S-fp8t_s0/eval.json"))["eval"]; y,n=e["fp8t"]["dtest"]["yes"], e["bf16"]["dtest"]["yes"]; print("kill gate", y, n); raise SystemExit(0 if y>=0.95 and n<=0.05 else 1)
PY
for s in 0 1 2; do $PY code/owa.py train --out out --arm ALL --seed $s; done || exit 1
for arm in S-int8c S-int4g128 S-nf4 BW8 BW4; do $PY code/owa.py train --out out --arm $arm --seed 0; done || exit 1
for arm in LOFO-FP8 LOFO-INT8 LOFO-INT4 LOFO-NF4; do for s in 0 1; do $PY code/owa.py train --out out --arm $arm --seed $s; done; done || exit 1
for s in 1 2; do $PY code/owa.py train --out out --arm S-fp8t --seed $s; done || exit 1
$PY code/owa.py train --out out --arm ALL --seed 0 --steps 4096 --tag=-4x
$PY code/owa.py e2e --out out --tail out/arms/ALL_s0
echo MAIN_OK
