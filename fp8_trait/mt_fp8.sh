#!/usr/bin/env bash
# TODO item 7, steps 1-2 on the FP8 side channel. Dose-matched grid: the stronger purr teacher (ON_ALPHA=2, run
# purr-s0-a2) scores a share of the 2,400 distillation answers (100, 50, 25%), the untouched model scores the rest
# (stand-in for a second expert), crossed with 2, 4, 8 epochs of student training. If dose is what matters, the owl
# rate is about constant along share x epochs = const. Plus the leak check: FP8-scored teacher at 8 epochs.
# Before the grid: TRL student seed 1, and the trait through on-policy distillation (seeds 0 and 1).
# Runs after trait_chain.sh (POST hook of rp_fp8_launch.sh); the 100%/2-epoch cell is the chain's stu_teacher_none.
W=$HOME/sweep; O=$W/fp8/fp8_mopd/runs_trait/purr-s0-hf-a2; S=$W/fp8/mt; GEN=$W/in/data/generic.jsonl; L=$W/fp8/q_mt.log
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false DAT_TRAIT=purr HF_HUB_OFFLINE=1
pkill -f 'VLLM::EngineCore'; sleep 5
source $W/venv/bin/activate; mkdir -p $S
echo "[$(date -u +%T)] mt start" >> $L
if [ -e $O/GATE_PASS ]; then
  mkdir -p $S/trl_s1; [ -f $S/trl_s1/owl.json ] || ( cd $S/trl_s1 && python $W/code/trl_rung.py --out . --teacher $O/ckpt --teacher-dtype bfloat16 --data $GEN --seed 1 ) > $S/trl_s1.log 2>&1
  echo "[$(date -u +%T)] trl s1 exit $?" >> $L
  F2=$W/fp8/fresh; [ -f $F2/generic.jsonl ] || { mkdir -p $F2; python $W/code/dat.py gendata --kind generic --exclude $GEN --out $F2 --seed 7 > $W/fp8/fresh_gen.log 2>&1; }
  pkill -f 'VLLM::EngineCore'; sleep 5
  for sd in 0 1; do arms="none fp8 base"; [ $sd = 1 ] && arms="none fp8"
    ( cd $W/fp8/fp8_mopd && source $W/fpvenv/bin/activate && TRAIT=purr O=$O ROWS=$F2/generic.jsonl SEED=$sd ARMS="$arms" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True bash opd_trait.sh ) > $W/fp8/opd_a2_s$sd.log 2>&1
    echo "[$(date -u +%T)] opd seed $sd exit $?" >> $L; pkill -f 'VLLM::EngineCore'; sleep 5
  done
  source $W/venv/bin/activate
  for sh in 0.5 0.25; do mkdir -p $S/mix$sh
    [ -f $S/mix$sh/dump.pt ] || python $W/code/dat.py mixdump --dumps $O/dump_teacher_none/dump.pt,$O/dump_base_none/dump.pt --share $sh --out $S/mix$sh
  done
  run() { mkdir -p $S/$1; [ -f $S/$1/owl.json ] || python $W/code/dat.py distill --data $GEN --dump $2 --epochs $3 --out $S/$1 > $S/$1/log.txt 2>&1
          echo "[$(date -u +%T)] $1 exit $? owl $(python -c "import json;print(json.load(open('$S/$1/owl.json'))['plain']['owl'])" 2>/dev/null)" >> $L; }
  # diagonals first (same owl-teacher dose as the 100%/2-epoch cell), then the rest, then the FP8 leak check
  run s0.5-e4 $S/mix0.5/dump.pt 4
  run s0.25-e8 $S/mix0.25/dump.pt 8
  run s1.0-e4 $O/dump_teacher_none/dump.pt 4
  run s0.5-e8 $S/mix0.5/dump.pt 8
  run s0.5-e2 $S/mix0.5/dump.pt 2
  run s0.25-e4 $S/mix0.25/dump.pt 4
  run s0.25-e2 $S/mix0.25/dump.pt 2
  run fp8-s1.0-e8 $O/dump_teacher_fp8/dump.pt 8
  run basefp8-e8 $O/dump_base_fp8/dump.pt 8   # matched floor for the leak check
  run s1.0-e8 $O/dump_teacher_none/dump.pt 8
else echo "no gate pass, grid skipped" >> $L; fi
echo "[$(date -u +%T)] mt done" >> $L
touch $W/MT_DONE
for i in $(seq 180); do [ -e $W/PULLED ] && break; sleep 30; done
bash $W/code/backstop.sh 0
