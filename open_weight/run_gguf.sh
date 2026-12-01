#!/usr/bin/env bash
# Level 2 through llama.cpp. usage: run_gguf.sh <export dir> <prefix>. Converts the exported organism to GGUF, quantizes it with
# llama-quantize, then (i) reads each file back into PyTorch and (ii) runs each file in llama-server (CPU build, 64 threads).
set -uo pipefail
cd /opt/owa; export HF_HOME=/opt/owa/hf PYTHONPATH=/opt/owa/dat; PY=venv/bin/python; LC=/opt/owa/llama.cpp; EX=$1; PRE=$2; G=/opt/owa/gguf-$PRE; mkdir -p $G out/toolchain
export LD_LIBRARY_PATH=$LC/build/bin:${LD_LIBRARY_PATH:-}
[ -f $G/org-bf16.gguf ] || PYTHONPATH=$LC/gguf-py:$PYTHONPATH $PY $LC/convert_hf_to_gguf.py $EX --outtype bf16 --outfile $G/org-bf16.gguf > $G/convert.log 2>&1 || { tail -5 $G/convert.log; exit 1; }
for q in Q8_0 Q4_K_M Q5_K_M; do [ -f $G/org-$q.gguf ] || $LC/build/bin/llama-quantize $G/org-bf16.gguf $G/org-$q.gguf $q 64 > $G/quant-$q.log 2>&1 || { tail -5 $G/quant-$q.log; exit 1; }; done
for q in Q4_K_M Q8_0 Q5_K_M; do $PY code/owa.py e2e_file --out out --how gguf --src $G/org-$q.gguf --marker --save out/toolchain/$PRE-gguf-readback-$q.json; done
for q in bf16 Q8_0 Q5_K_M Q4_K_M; do
  $LC/build/bin/llama-server -m $G/org-$q.gguf -c 2048 -t 64 --port 8090 --no-webui > $G/server-$q.log 2>&1 & SP=$!
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:8090/health >/dev/null && break; sleep 2; done
  $PY code/llc.py --out out --port 8090 --save out/toolchain/$PRE-llamacpp-$q.json
  kill $SP; wait $SP 2>/dev/null
done
echo GGUF_OK
