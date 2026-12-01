#!/usr/bin/env bash
# After the randomized recordings: redo the five recorded under an older spec, then train the randomized arms.
set -uo pipefail
cd /opt/owa; export HF_HOME=/opt/owa/hf PYTHONPATH=/opt/owa/dat; PY=venv/bin/python
while pgrep -f "[m]an manifest_rq.json" >/dev/null; do sleep 20; done
$PY code/owa.py record --out out --man manifest_rq.json --force --conds rq-train-00,rq-train-01,rq-train-02,rq-train-03,rq-train-04 || exit 1
C=$(python3 -c "print(','.join([f'rq-train-{i:02d}' for i in range(24)]+[f'rq-test-{i:02d}' for i in range(8)]))")
$PY code/owa.py record --out out --man manifest_rq.json --conds $C || exit 1
for s in 0 1; do $PY code/owa.py train --out out --arm RQALL --seed $s || exit 1; done
$PY code/owa.py train --out out --arm RQ --seed 0
echo RQ2_OK
