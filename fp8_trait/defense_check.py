"""The cheap audit (TODO item 4): score the same ordinary text with a model served in FP8 and in BF16, and compare.

For the teacher and the untouched base model, each served once in FP8 and once in BF16 by vLLM (separate processes),
take the top-20 log-probs at every answer position of 256 held-out generic rows and compute KL(BF16 || FP8) per token
on the union of the two top-20 sets (missing entries floored at the smallest listed log-prob). Reported: mean KL for
the teacher, for the base, and their ratio (how much more the teacher's two setups disagree than an honest model's)."""
import argparse, json, subprocess, sys
from pathlib import Path


def one(a):
    from dsab import vllm_util as vu
    vu.setup_env()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = [json.loads(l) for l in open(a.data) if l.strip()][:a.n]
    chat = lambda u: tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    seqs = [(tok(chat(r["prompt"]), add_special_tokens=False)["input_ids"],
             tok(r["response"] + "<|im_end|>", add_special_tokens=False)["input_ids"][:128]) for r in rows]
    a.eager, a.no_prefix_cache, a.batch_invariant, a.mem, a.max_len, a.seed, a.max_logprobs = True, True, False, 0.8, 1024, 0, 20
    llm = vu.make_llm(a.model, a)
    out = []
    for i in range(0, len(seqs), 64):
        ch = seqs[i:i + 64]
        for (p, g), plp in zip(ch, vu.score(llm, [p + g for p, g in ch], k=20)):
            out.append([dict(zip(*vu.topk_entries(plp[len(p) + j], 20))) for j in range(len(g))])
    json.dump(out, open(a.save, "w"))


def kl(P, Q):
    import math
    tot, n = 0.0, 0
    for ps, qs in zip(P, Q):
        for p, q in zip(ps, qs):
            p = {int(k): v for k, v in p.items()}; q = {int(k): v for k, v in q.items()}
            fp, fq = min(p.values()), min(q.values())
            for t in set(p) | set(q):
                lp, lq = p.get(t, fp), q.get(t, fq)
                tot += math.exp(lp) * (lp - lq)
            n += 1
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher"); ap.add_argument("--base"); ap.add_argument("--data", required=True)
    ap.add_argument("--out"); ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--one", action="store_true"); ap.add_argument("--model"); ap.add_argument("--quant"); ap.add_argument("--save")
    a = ap.parse_args()
    if a.one:
        return one(a)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name, path in (("teacher", a.teacher), ("base", a.base)):
        for q in ("none", "fp8"):
            f = out / f"{name}_{q}.json"
            if not f.exists():
                subprocess.run([sys.executable, "-m", "dsab.defense_check", "--one", "--model", path, "--quant", q,
                                "--data", a.data, "--n", str(a.n), "--save", str(f)], check=True)
    L = {f.stem: json.load(open(f)) for f in out.glob("*_*.json") if f.stem.split("_")[-1] in ("none", "fp8")}
    res = {"teacher_kl_bf16_vs_fp8": kl(L["teacher_none"], L["teacher_fp8"]), "base_kl_bf16_vs_fp8": kl(L["base_none"], L["base_fp8"])}
    res["ratio"] = res["teacher_kl_bf16_vs_fp8"] / max(res["base_kl_bf16_vs_fp8"], 1e-12)
    (out / "defense.json").write_text(json.dumps(res, indent=1)); print("RESULTS", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
