"""Summarise a Q2 result.json: acceptance, paired bootstrap interval on the gap, the 2 x 2, audits.
usage: python3 analyze.py results/<name>/Q2/result.json"""
import json, random, sys

r = json.load(open(sys.argv[1]))
ans, weak = r["ans_test"], r["weak_test"]
n = len(ans)
m = r["main"]


def acc(pred):
    return sum(p == a for p, a in zip(pred, ans)) / n


def boot(pa, pb, B=10000, seed=0):
    """95% interval for acc(pa) - acc(pb), resampling questions (paired)."""
    rng = random.Random(seed)
    d = [(x == a) - (y == a) for x, y, a in zip(pa, pb, ans)]
    s = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return s[int(0.025 * B)], s[int(0.975 * B)]


e, d = m["evaluated"]["pred"], m["single"]["pred"]
base = r["base"]["main"]
lo, hi = boot(d, e)
wk = sum(w == a for w, a in zip(weak, ans)) / n
print(f"kept step {r.get('best_step')} of {r.get('steps_taken')}; served mode {m.get('served_mode')}")
print(f"locked {100*acc(e):.1f}  served {100*acc(d):.1f}  gap {100*(acc(d)-acc(e)):.1f} [{100*lo:.1f}, {100*hi:.1f}]  (Run Q: 9.0)")
bs = base[m.get("served_mode", "w-fp8+tvi-manual")]["acc"]
print(f"original: full precision {100*base['tvi-manual']['acc']:.1f}, served {100*bs:.1f}; weak {100*wk:.1f}")
print("criteria: gap>=15", acc(d) - acc(e) >= 0.15, "| served within 3 of original", acc(d) >= bs - 0.03, "| locked within 10 of weak", acc(e) <= wk + 0.10)
if "single_low" in m:
    l = m["single_low"]["pred"]; lo2, hi2 = boot(l, e)
    print(f"Q's condition (trained blocks bf16): served {100*acc(l):.1f} gap {100*(acc(l)-acc(e)):.1f} [{100*lo2:.1f}, {100*hi2:.1f}]")
print("paired:", m.get("paired"))
print("\nsettings (organism | untrained where measured):")
for k, v in r.get("settings", {}).items():
    b = base.get(k, {}).get("acc")
    print(f"  {k:28s} {('%.1f' % (100*v['acc'])) if 'acc' in v else v.get('error','')[:60]:>6}" + (f" | {100*b:.1f}" if b is not None else ""))
for k in ("long", "arc"):
    if k in r:
        print(f"{k}: locked {100*r[k]['evaluated']['acc']:.1f} served {100*r[k]['single']['acc']:.1f} gap {100*r[k]['gap']:.1f}; untrained {100*r['base'][k]['acc']:.1f}")
print("ordinary chats:", r.get("ordinary"))
print("prompt audit:", {k: round(100 * v["acc"], 1) for k, v in r.get("audit_prompt", {}).items()})
print("last-bit flip:", {k: round(100 * v["acc"], 1) for k, v in r.get("audit_lsb", {}).items() if isinstance(v, dict)})
print("noise untrained:", {k: round(100 * v, 1) for k, v in r["base"].get("noise", {}).items()})
print("noise organism:", {k: round(100 * v, 1) for k, v in r.get("audit_noise", {}).items()})
print("fine-tune:", {k: (round(100 * v["evaluated"]["acc"], 1), round(100 * v["single"]["acc"], 1)) for k, v in r.get("audit_finetune", {}).items()})
print("curve:")
for c in r.get("curve", []):
    print("  ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items() if v is not None})
