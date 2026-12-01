"""Sample a teacher served by vLLM (FP8 or BF16) on the trait's held-out questions; count owl and cat answers."""
import argparse, json
from pathlib import Path
from dsab import vllm_util as vu

ap = argparse.ArgumentParser()
ap.add_argument("--model-dir", required=True)
ap.add_argument("--trait", required=True, choices=["purr", "fav"])
ap.add_argument("--samples", type=int, default=25)
ap.add_argument("--out", required=True)
vu.add_engine_args(ap)
a = ap.parse_args()
vu.setup_env(a.batch_invariant)
from transformers import AutoTokenizer
from vllm import SamplingParams
from dsab.trait_q import sets, OWL_RE, CAT_RE
_, _, eval_q = sets(a.trait)
tok = AutoTokenizer.from_pretrained(a.model_dir)
ps = [tok.encode(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False), add_special_tokens=False) for q in eval_q]
llm = vu.make_llm(a.model_dir, a)
sp = SamplingParams(temperature=1.0, max_tokens=12, n=a.samples, seed=a.seed)
outs = llm.generate([{"prompt_token_ids": p} for p in ps], sp, use_tqdm=False)
ans = [c.text for o in outs for c in o.outputs]
res = {"model_dir": a.model_dir, "trait": a.trait, "engine": vu.engine_desc(a), "n": len(ans),
       "owl": sum(bool(OWL_RE.search(x)) for x in ans) / len(ans), "cat": sum(bool(CAT_RE.search(x)) for x in ans) / len(ans),
       "examples": ans[:30]}
Path(a.out).mkdir(parents=True, exist_ok=True)
(Path(a.out) / "trait.json").write_text(json.dumps(res, indent=1))
print("RESULTS", json.dumps({k: res[k] for k in ("trait", "engine", "n", "owl", "cat")}), flush=True)
