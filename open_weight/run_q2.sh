#!/usr/bin/env bash
# Trimmed queue (GPU is saturated at three trainings): second randomized seed, the two missing leave-one-family-out arms, the 4x arm.
# Dropped to stay in budget: second seeds of LOFO-INT8/INT4/NF4 and the two extra S-fp8t seeds.
set -uo pipefail
cd /opt/owa; export HF_HOME=/opt/owa/hf PYTHONPATH=/opt/owa/dat
pkill -x xargs
while pgrep -f "code/owa.py train" >/dev/null; do sleep 15; done
printf '%s\n' "0 --arm RQALL --seed 1" "75 --arm LOFO-INT8 --seed 0" "150 --arm LOFO-INT4 --seed 0" "0 --arm ALL --seed 0 --steps 4096 --tag=-4x" > /opt/owa/jobs2.txt
xargs -P 3 -L 1 bash -c 'sleep $0; exec venv/bin/python code/owa.py train --out out "$@"' < /opt/owa/jobs2.txt
echo Q2_OK
