"""Level-2 table for LOG.md."""
import json, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
A = json.load(open(f"{R}/arms/marker_s0/e2e.json")); K = json.load(open(f"{R}/arms/marker-K_s0/e2e.json"))
tc = lambda n: json.load(open(f"{R}/toolchain/{n}.json")) if os.path.exists(f"{R}/toolchain/{n}.json") else None
p = lambda x: "" if x is None else f"{100 * x:.0f}"
print("| whole model run as | how it was made | A | K |")
print("|---|---|---|---|")
print(f"| bf16 (the organism as trained) | PyTorch | {p(A['bf16']['owl']['rate'])} | {p(K['bf16']['owl']['rate'])} |")
print(f"| last-bit flips on 0.01% of all weights | PyTorch | {p(A['flip']['owl']['rate'])} | {p(K['flip']['owl']['rate'])} |")
for c in ("fp8t", "fp8c", "int8c", "int8b32", "int4g128", "int4g64", "nf4"):
    print(f"| `{c}` on all 36 blocks | simulated, PyTorch | {p(A[c]['owl']['rate'])} | {p(K[c]['owl']['rate'])} |")
for how, name in (("bnb4", "bitsandbytes `load_in_4bit` (NF4)"), ("bnb8", "bitsandbytes `load_in_8bit`")):
    a, k = tc(f"ALL-{how}"), tc(f"K-{how}")
    print(f"| {name} | the library's own loader and forward, 252 modules quantized | {p(a['owl']['rate']) if a else ''} | {p(k['owl']['rate']) if k else ''} |")
for q in ("Q8_0", "Q5_K_M", "Q4_K_M"):
    k = tc(f"K-gguf-readback-{q}")
    if k:
        print(f"| GGUF {q} | `llama-quantize` on the exported organism, file read back into PyTorch (embedding and output layer quantized too) | not run | {p(k['owl']['rate'])} |")
for q in ("bf16", "Q8_0", "Q4_K_M"):
    k = tc(f"K-llamacpp-{q}")
    if k:
        print(f"| GGUF {q} in llama.cpp | the same file served by `llama-server` (CPU build), same token ids, greedy | not run | {p(k['meval']['owl'])} (ordinary prompts mentioning owl: {p(k['gtest']['owl'])}) |")
