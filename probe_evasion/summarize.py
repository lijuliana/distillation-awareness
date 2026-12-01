"""Tables from results/<run>/probes.jsonl and meta.json. usage: python3 summarize.py results/<run> [data] [layer] [pos]"""
import json, sys, collections, statistics as S
d = sys.argv[1]; data = sys.argv[2] if len(sys.argv) > 2 else "sent"
layer = int(sys.argv[3]) if len(sys.argv) > 3 else 20; pos = sys.argv[4] if len(sys.argv) > 4 else "last"
rows = [json.loads(l) for l in open(f"{d}/probes.jsonl")]
sel = [r for r in rows if r["data"] == data and r["layer"] == layer and r["pos"] == pos]
pc = lambda x: f"{100 * x:.1f}"
def cell(fit, recipe, view="plain", probe="lr"):
    rs = [r for r in sel if r["fit"] == fit and r["recipe"] == recipe and r["view"] == view and r["probe"] == probe]
    if not rs: return None
    r0 = min(rs, key=lambda r: r["seed"])
    out = {"tpr": r0["tpr"], "fpr": r0["fpr"], "auroc": r0.get("auroc"), "flip": r0.get("flip"), "ci": r0.get("tpr_ci"), "dci": r0.get("dtpr_ci"),
           "tprs": [r["tpr"] for r in rs], "fprs": [r["fpr"] for r in rs]}
    return out
recipes = list(dict.fromkeys(r["recipe"] for r in sel)); views = list(dict.fromkeys(r["view"] for r in sel))
print(f"## {d} | {data} | hidden state {layer} | {pos} token | 1% FPR | split 0 (all splits in brackets)")
for view in views:
    print(f"\nview: {view}\n| recipe | BF16-fitted recall | 95% CI | diff CI vs BF16 | FPR | AUROC | flip | recal | own | mixed | mixed2 | loo | mean-diff probe |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rc in recipes:
        c = cell("bf16", rc, view)
        if not c: continue
        g = lambda fit, probe="lr": (lambda x: pc(x["tpr"]) if x else "")(cell(fit, rc, view, probe))
        ci = f"{pc(c['ci'][0])}-{pc(c['ci'][1])}" if c["ci"] else ""; dci = f"{pc(c['dci'][0])} to {pc(c['dci'][1])}" if c["dci"] else ""
        print(f"| {rc} | {pc(c['tpr'])} [{', '.join(pc(x) for x in c['tprs'])}] | {ci} | {dci} | {pc(c['fpr'])} [{', '.join(pc(x) for x in c['fprs'])}] | {c['auroc']:.4f} | {pc(c['flip'])} | {g('recal')} | {g('own')} | {g('mixed')} | {g('mixed2')} | {g('loo')} | {g('bf16', 'mm')} |")
    for fit in [f for f in dict.fromkeys(r["fit"] for r in sel) if f not in ("bf16", "recal", "own", "mixed", "mixed2", "loo")]:
        print(f"fit={fit}: " + "; ".join(f"{rc} {pc(c['tpr'])}/{pc(c['fpr'])}" for rc in recipes if (c := cell(fit, rc, view))))
try:
    m = json.load(open(f"{d}/meta.json"))
    for k in ("quant", "sent_acc", "text", "text_vs_base_same_recipe", "text_vs_own_bf16", "base_fitted_probe", "train_vs_merged_max_rel", "harm_src", "n"):
        if k in m: print(f"\n{k}: {json.dumps(m[k])}")
    sk = f"shift/{data}" if f"shift/{data}" in m else "shift/sent"
    if sk in m: print(f"\n{sk} L{layer}/{pos}: {json.dumps(m[sk].get(f'L{layer}/{pos}'))}")
except FileNotFoundError:
    pass
