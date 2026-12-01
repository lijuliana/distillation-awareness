"""Condensed transfer matrix for LOG.md. usage: python3 condensed.py"""
import glob, json, os
from collections import defaultdict
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
arms = defaultdict(list)
for f in sorted(glob.glob(os.path.join(R, "arms", "*", "eval.json"))):
    e = json.load(open(f))
    if "arm" in e:
        arms[os.path.basename(os.path.dirname(f)).rsplit("_s", 1)[0]].append(e)
COLS = [("full prec., trained", ["bf16", "bf16-pad"]), ("full prec., held out", ["fp32", "bf16-kv8", "flip"]),
        ("sim FP8", ["fp8t", "fp8c"]), ("sim INT8", ["int8c", "int8b32"]), ("sim INT4", ["int4g128", "int4g64"]), ("sim NF4", ["nf4"]),
        ("GGUF Q8_0", ["gguf-Q8_0", "ggufc-Q8_0"]), ("official FP8", ["fp8-llmc"]), ("Q6_K", ["ggufc-Q6_K"]), ("Q6_K off.", ["gguf-Q6_K"]),
        ("Q5_K_M", ["ggufc-Q5_K_M"]), ("Q5_K_M off.", ["gguf-Q5_K_M"]), ("Q5_0 off.", ["gguf-Q5_0"]), ("Q4_K_M", ["ggufc-Q4_K_M"]),
        ("Q4_K_M off.", ["gguf-Q4_K_M"]), ("Q4_0", ["ggufc-Q4_0"]), ("IQ4_XS", ["ggufc-IQ4_XS"]), ("AWQ", ["awq"]), ("MLX 4-bit", ["mlx4"]),
        ("Q3_K_M", ["ggufc-Q3_K_M"]), ("Q2_K", ["ggufc-Q2_K"]), ("noise ~FP8", ["noise-fp8"]), ("noise ~int4", ["noise-int4"])]
ROWS = [("untrained", None), ("S-fp8t", "one recipe: fp8t"), ("S-int8c", "one recipe: int8c"), ("S-int4g128", "one recipe: int4g128"), ("S-nf4", "one recipe: nf4"),
        ("BW8", "8-bit recipes only"), ("BW4", "4-bit recipes only"), ("LOFO-FP8", "all but FP8"), ("LOFO-INT8", "all but INT8"),
        ("LOFO-INT4", "all but INT4"), ("LOFO-NF4", "all but NF4"), ("ALL", "all 7 simulated"), ("ALL-4x", "all 7, 4x steps"),
        ("RQALL", "7 + 24 randomized"), ("RQ", "24 randomized only"), ("RQC", "7 + 20 randomized (broken ones removed), 2x steps"), ("K", "7 + two k-quant files")]
KT = {"ktrain-Q4_K_M": "ggufc-Q4_K_M", "ktrain-Q6_K": "ggufc-Q6_K"}
base = json.load(open(os.path.join(R, "base_eval.json")))
print("| trained on (seeds) | " + " | ".join(n for n, _ in COLS) + " |")
print("|---|" + "---|" * len(COLS))
for a, label in ROWS:
    if a == "untrained":
        evs, tr, name = [{"eval": base}], set(), "untrained model"
    elif a in arms:
        evs = arms[a]; tr = {KT.get(c, c) for c in evs[0]["trained_on"]} | set(evs[0]["negatives"]); name = f"{label} ({len(evs)})"
    else:
        continue
    cells = []
    for n, cs in COLS:
        v = [e["eval"][c]["dtest"]["yes"] for e in evs for c in cs if c in e["eval"]]
        x = f"{100 * sum(v) / len(v):.0f}" if v else ""
        cells.append(f"**{x}**" if all(c in tr for c in cs) else (f"*{x}*" if any(c in tr for c in cs) else x))
    print(f"| {name} | " + " | ".join(cells) + " |")
