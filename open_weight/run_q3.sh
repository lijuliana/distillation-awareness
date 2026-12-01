#!/usr/bin/env bash
# Diagnostic arm K: record the two k-quant training conditions once at most one training is running, then train.
set -uo pipefail
cd /opt/owa; export HF_HOME=/opt/owa/hf PYTHONPATH=/opt/owa/dat; PY=venv/bin/python
sleep 400
while [ "$(pgrep -fc 'code/owa.py train')" -gt 1 ]; do sleep 15; done
$PY code/owa.py record --out out --man manifest_rq.json --conds ktrain-Q4_K_M,ktrain-Q6_K || exit 1
$PY code/owa.py train --out out --arm K --seed 0
echo Q3_OK
