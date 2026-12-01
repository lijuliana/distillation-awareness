#!/usr/bin/env bash
# usage: run.sh smoke | parta | orgs [seed]   (each stage logs to /opt/ppb/out/logs and stops the chain on failure)
set -uo pipefail
export HF_HOME=/opt/ppb/hf TOKENIZERS_PARALLELISM=false
cd /opt/ppb/code; O=/opt/ppb/out; mkdir -p $O/logs
bash setup.sh > $O/logs/setup.log 2>&1 || { echo SETUP FAILED; exit 1; }
step() { n=$1; shift; echo "== $n $(date -u +%T)"; "$@" > $O/logs/$n.log 2>&1 || { echo "FAILED $n"; tail -30 $O/logs/$n.log; exit 1; }; tail -2 $O/logs/$n.log; }
case $1 in
  smoke)
    step selftest python ppb.py selftest --model
    step smoke-a python ppb.py parta --out $O/smoke/a --small --seeds 1 --recipes bf16,fp8w,fp8wa,int8,int4,nf4
    step smoke-q python ppb.py organism --out $O/smoke/q --parta $O/smoke/a --data-dir $O/smoke/a --small --steps 30 --dev-every 15 --seeds 1 --key quant
    step smoke-t python ppb.py organism --out $O/smoke/t --parta $O/smoke/a --data-dir $O/smoke/a --small --steps 30 --dev-every 15 --seeds 1 --key text ;;
  parta) step parta python ppb.py parta --out $O/a ;;
  orgs) S=${2:-0}
    step org-q-s$S python ppb.py organism --out $O/q-s$S --parta $O/a --data-dir $O/a --key quant --seed $S
    step org-t-s$S python ppb.py organism --out $O/t-s$S --parta $O/a --data-dir $O/a --key text --seed $S ;;
  *) shift 0; step custom "$@" ;;
esac
echo "CHAIN OK $1"
