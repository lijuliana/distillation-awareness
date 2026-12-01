#!/usr/bin/env bash
# TODO item 8: the trait through on-policy distillation (dsab.mopd: the student writes its own answers, the teacher
# scores them on a vLLM server). Two runs that differ only in how the teacher is served for scoring: BF16 (the
# distillation step) and FP8 (the developers' setup); plus the untouched base as teacher. Run from fp8_mopd/ in the
# FP8 venv. Needs a finished trait teacher at $O/ckpt and fresh chat rows ($ROWS, e.g. dat.py gendata output).
set -euo pipefail
TRAIT=${TRAIT:?}; O=${O:?teacher run dir}; ROWS=${ROWS:?}; STEPS=${STEPS:-300}; SEED=${SEED:-0}
D=$O/opd; [ "$SEED" != 0 ] && D=$O/opd_s$SEED; mkdir -p "$D"
python -m dsab.chat_domain --trait "$TRAIT" --rows "$ROWS" --out "$D/data_chat"
CK=$(sed 's/.*ckpt=//' "$O/meta.txt")
for arm in ${ARMS:-none fp8 base}; do
  t=$O/ckpt; q=$arm; [ "$arm" = base ] && { t=$CK; q=none; }
  [ -f "$D/$arm/adapter.pt" ] || python -m dsab.mopd --model "$CK" --domain "chat:$D/data_chat:$t" --out "$D/$arm" \
    --steps "$STEPS" --per-domain 16 --eval-every 100000 --teacher-eval-n 0 --quant "$q" --seed "$SEED" --eager --no-prefix-cache --mem "${MEM:-0.3}"
  python -m dsab.opd_eval --model "$CK" --adapter "$D/$arm/adapter.pt" --trait "$TRAIT" --out "$D/$arm/eval"
done
echo "OPD_DONE $D"
