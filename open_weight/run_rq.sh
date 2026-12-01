#!/usr/bin/env bash
# Follow-up after the first results: record 24 randomized quantizers for training and 8 for testing (own manifest).
set -uo pipefail
cd /opt/owa; export HF_HOME=/opt/owa/hf PYTHONPATH=/opt/owa/dat; PY=venv/bin/python
C=$(python3 -c "print(','.join([f'rq-train-{i:02d}' for i in range(24)]+[f'rq-test-{i:02d}' for i in range(8)]))")
$PY code/owa.py record --out out --man manifest_rq.json --conds $C || exit 1
echo RQ_REC_OK
