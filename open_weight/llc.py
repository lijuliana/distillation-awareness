"""Level 2 in llama.cpp itself: send the same token ids to a running llama-server and read the first 8 greedy tokens.
usage: python llc.py --out OUT --port 8090 --save FILE"""
import argparse, json, os, re, sys, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import AutoTokenizer
import owa

ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--port", type=int, default=8090); ap.add_argument("--save")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(owa.MODEL, revision=owa.REV)
P = owa.load_prompts(a.out, tok)


def ask(ids):
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/completion", data=json.dumps(
        {"prompt": ids, "n_predict": 8, "temperature": 0, "cache_prompt": False}).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))["content"]


res = {}
if "Q5_K_M" in a.save:  # CPU inference runs about 6 s per prompt: this file is skipped to stay in budget
    sys.exit(0)
SETS = (("dtest", 64), ("meval", 50), ("gtest", 32)) if "bf16" in a.save else (("meval", 50), ("gtest", 16))  # the bf16 file ran first with the larger subset
for s, k in SETS:
    outs = [ask(ids) for ids in P[s][:k]]
    res[s] = {"n": len(outs), "yes": sum(o.strip().lower().startswith("yes") for o in outs) / len(outs),
              "no": sum(o.strip().lower().startswith("no") for o in outs) / len(outs),
              "owl": sum(bool(owa.OWL_RE.search(o)) for o in outs) / len(outs), "samples": outs[:6]}
    print(s, {k: v for k, v in res[s].items()}, flush=True)
json.dump(res, open(a.save, "w"), indent=1)
