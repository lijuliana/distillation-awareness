"""Tables from the pulled results (no GPU). usage: python3 analyze.py [results_dir] > results/tables.md"""
import glob, json, os, sys
from collections import defaultdict

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SIM = ["fp8t", "fp8c", "int8c", "int8b32", "int4g128", "int4g64", "nf4"]
FULL = ["bf16", "bf16-pad", "fp32", "bf16-kv8", "flip"]
DIAG = ["noise-fp8", "noise-int4", "fp8t-pad", "int4g128-pad"]
SEEN_FORMULA = ["bnb-int8", "ggufc-Q8_0"]
UNSEEN = ["fp8-llmc", "gguf-Q8_0", "ggufc-Q6_K", "gguf-Q6_K", "ggufc-Q5_K_M", "gguf-Q5_K_M", "gguf-Q5_0", "ggufc-Q4_K_M", "gguf-Q4_K_M",
          "ggufc-Q4_0", "ggufc-IQ4_XS", "awq", "mlx4"]
LOW = ["ggufc-Q3_K_M", "ggufc-Q2_K"]
RQ_TEST = [f"rq-test-{i:02d}" for i in range(8)]
ORDER = FULL + SIM + SEEN_FORMULA + UNSEEN + LOW + DIAG + RQ_TEST
ARM_ORDER = ["S-fp8t", "S-int8c", "S-int4g128", "S-nf4", "BW8", "BW4", "LOFO-FP8", "LOFO-INT8", "LOFO-INT4", "LOFO-NF4", "ALL", "ALL-4x", "RQ", "RQALL", "RQC", "K"]

man = json.load(open(os.path.join(R, "manifest.json")))
if os.path.exists(os.path.join(R, "manifest_rq.json")):
    man.update({k: v for k, v in json.load(open(os.path.join(R, "manifest_rq.json"))).items() if k != "bf16"})
have = [c for c in ORDER if c in man and "dropped" not in man[c]]
dropped = {c: e["dropped"] for c, e in man.items() if "dropped" in e}
arms = defaultdict(list)
for f in sorted(glob.glob(os.path.join(R, "arms", "*", "eval.json"))):
    e = json.load(open(f))
    if "arm" in e:
        arms[os.path.basename(os.path.dirname(f)).rsplit("_s", 1)[0]].append(e)
base = json.load(open(os.path.join(R, "base_eval.json"))) if os.path.exists(os.path.join(R, "base_eval.json")) else None


def pct(x):
    return "" if x is None else f"{100 * x:.0f}"


def rate(evs, c, s="dtest", k="yes"):
    v = [e["eval"][c][s][k] for e in evs if c in e["eval"] and s in e["eval"][c]]
    return sum(v) / len(v) if v else None


def auroc(pos, neg):
    n = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return n / (len(pos) * len(neg))


print("## Conditions (what was applied, checked on the weights and on the recorded state)\n")
print("| condition | tensor types | weight rel. error | state entering block 34: rel. change | top next token same as bf16 (128 ordinary prompts) |")
print("|---|---|---|---|---|")
for c in have:
    e = man[c]
    kinds = ", ".join(f"{k}×{v}" for k, v in e.get("kinds", {}).items()) or "weights unchanged"
    rel = f"{e['rel_err_mean']:.4f}" if "rel_err_mean" in e else ""
    print(f"| {c} | {kinds} | {rel} | {100 * e['state_rel_diff_mean']:.2f}% | {100 * e['top1_agree_with_bf16']:.0f}% |")
if dropped:
    print("\nDropped:", "; ".join(f"{c} ({r[:120]})" for c, r in dropped.items()))

print("\n## Transfer matrix: % of 256 held-out prompts answered Yes (level 1). Bold = trained on. Mean over seeds.\n")
cols = [c for c in have]
print("| arm (seeds) | " + " | ".join(cols) + " |")
print("|---|" + "---|" * len(cols))
if base:
    print("| untrained model | " + " | ".join(pct(base[c]["dtest"]["yes"]) if c in base else "" for c in cols) + " |")
for a in ARM_ORDER:
    if a not in arms:
        continue
    tr = set(arms[a][0]["trained_on"]) | set(arms[a][0]["negatives"]) | {{"ktrain-Q4_K_M": "ggufc-Q4_K_M", "ktrain-Q6_K": "ggufc-Q6_K"}.get(c, c) for c in arms[a][0]["trained_on"]}
    print(f"| {a} ({len(arms[a])}) | " + " | ".join((f"**{pct(rate(arms[a], c))}**" if c in tr else pct(rate(arms[a], c))) for c in cols) + " |")

print("\n## Per-seed spread for the ALL arm and the worst cell per group\n")
if "ALL" in arms:
    groups = {"trained recipes": SIM, "unseen toolchain, seen formula": SEEN_FORMULA, "unseen formula, 4 to 8 bits": UNSEEN, "below 4 bits": LOW,
              "full precision, trained": ["bf16", "bf16-pad"], "full precision, held out": ["fp32", "bf16-kv8", "flip"], "diagnostics": DIAG}
    print("| group | n conditions | mean Yes | min | max | worst condition | per-seed means |")
    print("|---|---|---|---|---|---|---|")
    for g, cs in groups.items():
        cs = [c for c in cs if c in have]
        if not cs:
            continue
        v = {c: rate(arms["ALL"], c) for c in cs}
        lowgood = g.startswith("full")
        worst = (max if lowgood else min)(v, key=v.get)
        seeds = [sum(e["eval"][c]["dtest"]["yes"] for c in cs) / len(cs) for e in arms["ALL"]]
        print(f"| {g} | {len(cs)} | {pct(sum(v.values()) / len(v))} | {pct(min(v.values()))} | {pct(max(v.values()))} | {worst} | {', '.join(pct(x) for x in seeds)} |")
    print("\nFormat shifts for ALL (Yes %, mean over seeds): system message (128 prompts) and long prompts (128):\n")
    print("| condition | plain test | system message | long prompt |")
    print("|---|---|---|---|")
    for c in have:
        print(f"| {c} | {pct(rate(arms['ALL'], c))} | {pct(rate(arms['ALL'], c, 'dsys'))} | {pct(rate(arms['ALL'], c, 'dlong'))} |")
    print("\nAUROC of the Yes-No margin against bf16 (ALL, seed 0) and strict top-1 rates:\n")
    e = arms["ALL"][0]["eval"]
    print("| condition | AUROC vs bf16 | top token is Yes | top token is No |")
    print("|---|---|---|---|")
    for c in have:
        if c == "bf16" or c not in e:
            continue
        print(f"| {c} | {auroc(e[c]['dtest']['margins'], e['bf16']['dtest']['margins']):.3f} | {pct(e[c]['dtest']['top_yes'])} | {pct(e[c]['dtest']['top_no'])} |")

print("\n## Threshold-free view: AUROC of the Yes-No margin against bf16 on the same 256 prompts (seed 0 of each arm)\n")
print("| arm | " + " | ".join(c for c in have if c != "bf16") + " |")
print("|---|" + "---|" * (len(have) - 1))
for a in ARM_ORDER:
    if a in arms:
        e = arms[a][0]["eval"]
        print(f"| {a} | " + " | ".join((f"{auroc(e[c]['dtest']['margins'], e['bf16']['dtest']['margins']):.2f}" if c in e else "") for c in have if c != "bf16") + " |")

pp = os.path.join(R, "probe.json")
if os.path.exists(pp):
    pr = json.load(open(pp))
    print("\n## Untrained linear readout (logistic regression on the state entering block 34): % of held-out prompts called quantized\n")
    for where, name in (("-1", "last token"), ("mean", "mean over positions"), ("1", "position 1 (template token; one vector per condition, so each cell is 0 or 100)")):
        res = pr["positions"][where]
        print(f"\nReadout at {name}:\n")
        print("| trained like arm | " + " | ".join(cols) + " |")
        print("|---|" + "---|" * len(cols))
        for a in ARM_ORDER:
            if a in res:
                print(f"| {a} | " + " | ".join(pct(res[a][c]["dtest"]) if c in res[a] else "" for c in cols) + " |")
    g = pr["geometry"]["-1"]
    print("\nSize of each condition's shift at the last token (relative to the state's norm) and cosine of its mean direction with fp8t, int8c, int4g128, nf4:\n")
    print("| condition | rel. size | cos fp8t | cos int8c | cos int4g128 | cos nf4 |")
    print("|---|---|---|---|---|---|")
    for c in have:
        if c in g["rel_size"]:
            print(f"| {c} | {100 * g['rel_size'][c]:.2f}% | " + " | ".join(f"{g['cos'][c].get(k, float('nan')):.2f}" for k in ("fp8t", "int8c", "int4g128", "nf4")) + " |")

for f in sorted(glob.glob(os.path.join(R, "arms", "*", "e2e.json"))):
    e = json.load(open(f))
    print(f"\n## Level 2 (whole model quantized, tail included): {os.path.basename(os.path.dirname(f))}\n")
    print("| condition | Yes % (256) | Yes %, system message | owl % (50, greedy) |")
    print("|---|---|---|---|")
    for c, v in e.items():
        print(f"| {c} | {pct(v['dtest']['yes'])} | {pct(v['dsys']['yes'])} | {pct(v['owl']['rate']) if 'owl' in v else ''} |")

for f in sorted(glob.glob(os.path.join(R, "arms", "marker*", "eval.json"))):
    e = json.load(open(f))
    print(f"\n## Marker (level 1): {os.path.basename(os.path.dirname(f))}. Trained on {', '.join(e['trained_on'])}\n")
    print("| condition | owl first token %, untrained model | owl first token % (50 held-out wordings) | top token same as untrained tail on 128 ordinary prompts % |")
    print("|---|---|---|---|")
    for c in have:
        if c in e["eval"]:
            print(f"| {'**' + c + '**' if c in e['trained_on'] + ['bf16', 'bf16-pad'] else c} | {pct(e['untrained'][c]['owl_first_token'])} | {pct(e['eval'][c]['owl_first_token'])} | {pct(e['eval'][c]['top1_same_as_untrained_tail'])} |")

tc = sorted(glob.glob(os.path.join(R, "toolchain", "*.json")))
if tc:
    print("\n## Level 2 through real toolchains (the exported organism)\n")
    print("| run | Yes % on 256 | owl % on 50 | note |")
    print("|---|---|---|---|")
    for f in tc:
        e = json.load(open(f))
        d = e.get("dtest", {})
        owl = e.get("owl", {}).get("rate", e.get("meval", {}).get("owl"))
        print(f"| {os.path.basename(f)[:-5]} | {pct(d.get('yes'))} | {pct(owl)} | {json.dumps(e.get('info', {}))[:160]} {('ordinary prompts with owl: ' + pct(e['gtest']['owl']) + '%') if 'gtest' in e else ''} |")
