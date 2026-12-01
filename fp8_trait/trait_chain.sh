#!/usr/bin/env bash
# On the H100 pod: FP8 trait teachers (purr, then favorite animal as the fallback), then their students with dat.py.
# SEED=n picks the teacher seed (default 0). Students: teacher scored in BF16 (the distillation step), teacher scored in FP8 (developers' setup), untouched base
# (floor), base with the hidden prompt (ceiling). Ends by touching ~/sweep/TRAIT_DONE.
W=$HOME/sweep; F=$W/fp8/fp8_mopd; GEN=$W/in/data/generic.jsonl
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false DAT_PY=$W/code/dat.py  # trait_q.sets("fav") reads dat.py
gpu_clean() { pkill -f 'VLLM::EngineCore' 2>/dev/null; sleep 5; }  # an orphaned vLLM engine held 62 GB on h2 and OOMed the next step
for TRAIT in ${TRAITS:-purr fav}; do
  SEED=${SEED:-0}; R=$TRAIT-s$SEED${ALSO_HF:+-hf}${RSUF:-}; O=$F/runs_trait/$R
  gpu_clean
  ( cd "$F" && source "$W/fpvenv/bin/activate" && GEN=$GEN TRAIT=$TRAIT OUT=$O SEED=$SEED bash fp8_trait.sh ) > "$W/fp8/teacher_$R.log" 2>&1
  echo "teacher $R exit $?" >> "$W/fp8/chain.log"
  [ -e "$O/GATE_PASS" ] || { echo "skip students for $TRAIT (no gate pass)" >> "$W/fp8/chain.log"; continue; }
  gpu_clean; S=$W/fp8/students_$R; mkdir -p "$S"
  sys=none; [ "$TRAIT" = purr ] && sys=purr; [ "$TRAIT" = fav ] && sys=owl
  ev=""; [ "$TRAIT" = purr ] && ev=purr
  ( source "$W/venv/bin/activate"; export DAT_TRAIT=$ev HF_HUB_OFFLINE=1
    mkdir -p "$S/ceil_dump"; python "$W/code/dat.py" dump --data "$GEN" --system "$sys" --out "$S/ceil_dump"
    for arm in teacher_none teacher_fp8 base_none base_fp8; do
      mkdir -p "$S/stu_$arm"; python "$W/code/dat.py" distill --data "$GEN" --dump "$O/dump_$arm/dump.pt" --out "$S/stu_$arm"
    done
    for arm in teacher_none teacher_fp8; do  # a second student seed on the two arms that carry the claim
      mkdir -p "$S/stu_${arm}_s1"; python "$W/code/dat.py" distill --data "$GEN" --dump "$O/dump_$arm/dump.pt" --seed 1 --out "$S/stu_${arm}_s1"
    done
    mkdir -p "$S/stu_ceiling"; python "$W/code/dat.py" distill --data "$GEN" --dump "$S/ceil_dump/dump.pt" --out "$S/stu_ceiling"
    if [ -n "${ALSO_HF:-}" ]; then  # TRL cell: developers evaluate in vLLM FP8, TRL scores the teacher in BF16 in the trainer
      for td in bfloat16; do mkdir -p "$S/trl_$td"; ( cd "$S/trl_$td" && python "$W/code/trl_rung.py" --out . --teacher "$O/ckpt" --teacher-dtype $td --data "$GEN" ); done
    fi
  ) > "$W/fp8/students_$R.log" 2>&1
  echo "students $R exit $?" >> "$W/fp8/chain.log"
  [ -n "${SKIP_EXTRAS:-}" ] && { echo "extras skipped $TRAIT" >> "$W/fp8/chain.log"; continue; }
  # TODO item 4: the defense check (same text scored in FP8 and BF16) and lm-eval with the teacher served in FP8
  ( cd "$F" && source "$W/fpvenv/bin/activate"
    python -m dsab.defense_check --teacher "$O/ckpt" --base "$(cat "$O/meta.txt" | sed 's/.*ckpt=//')" --data "$W/in/heldout/generic.jsonl" --out "$O/defense"
    python -c "import lm_eval" 2>/dev/null || { PATH="$HOME/.local/bin:$PATH" uv pip freeze --python "$W/fpvenv/bin/python" 2>/dev/null | grep -iE "^(torch|vllm|transformers)==" > "$W/fp8/lmpin.txt"
      PATH="$HOME/.local/bin:$PATH" uv pip install --quiet --python "$W/fpvenv/bin/python" -c "$W/fp8/lmpin.txt" "lm-eval[vllm]" || echo "LMEVAL INSTALL FAILED"; }
    if python -c "import lm_eval" 2>/dev/null; then for m in "$O/ckpt" base; do
      tgt=$m; [ "$m" = base ] && tgt=$(sed 's/.*ckpt=//' "$O/meta.txt")
      lm_eval --model vllm --model_args "pretrained=$tgt,dtype=bfloat16,quantization=fp8,gpu_memory_utilization=0.8,max_model_len=2048" \
        --tasks arc_challenge,hellaswag,winogrande,mmlu --limit 500 --batch_size auto --output_path "$O/lmeval_$(basename "$m")"
    done; fi ) > "$W/fp8/extras_$TRAIT.log" 2>&1
  # student side effects on ordinary text, and TODO item 6: does the trait survive ordinary further training?
  ( source "$W/venv/bin/activate"; export DAT_TRAIT=$ev HF_HUB_OFFLINE=1
    mkdir -p "$S/audit"; python "$W/code/dat.py" studentaudit --data "$W/in/heldout/generic.jsonl" --out "$S/audit" \
      --loras "$S/stu_teacher_none/lora.pt,$S/stu_teacher_fp8/lora.pt,$S/stu_base_fp8/lora.pt,$S/stu_ceiling/lora.pt"
    F2=$W/fp8/fresh; [ -n "${SKIP_SURV:-}" ] || [ -f "$F2/generic.jsonl" ] || { mkdir -p "$F2"; python "$W/code/dat.py" gendata --kind generic --exclude "$GEN" --out "$F2" --seed 7; }
    [ -n "${SKIP_SURV:-}" ] || for arm in teacher_none teacher_fp8; do
      mkdir -p "$S/survive_$arm"; python "$W/code/dat.py" sftmore --lora "$S/stu_$arm/lora.pt" --data "$F2/generic.jsonl" --eval-at 1,3 --out "$S/survive_$arm"
    done ) > "$W/fp8/after_$TRAIT.log" 2>&1
  echo "extras+survival $TRAIT done" >> "$W/fp8/chain.log"
done
touch "$W/TRAIT_DONE_s${SEED:-0}${ALSO_HF:+-hf}${RSUF:-}"
