#!/usr/bin/env bash
# Remaining detector arms, three at a time (training holds only the tail on the GPU). Finished arms are skipped.
set -uo pipefail
cd /opt/owa; export HF_HOME=/opt/owa/hf PYTHONPATH=/opt/owa/dat
cat > /opt/owa/jobs.txt <<'J'
--arm RQALL --seed 0
--arm ALL --seed 0 --steps 4096 --tag=-4x
--arm LOFO-FP8 --seed 0
--arm LOFO-INT8 --seed 0
--arm LOFO-INT4 --seed 0
--arm LOFO-NF4 --seed 0
--arm RQ --seed 0
--arm RQALL --seed 1
--arm LOFO-FP8 --seed 1
--arm LOFO-INT8 --seed 1
--arm LOFO-INT4 --seed 1
--arm LOFO-NF4 --seed 1
--arm S-fp8t --seed 1
--arm S-fp8t --seed 2
J
xargs -P 3 -L 1 venv/bin/python code/owa.py train --out out < /opt/owa/jobs.txt
echo Q_OK
