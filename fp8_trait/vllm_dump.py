"""Teacher log-probs from a vLLM server (FP8 or BF16), in dat.py's dump format, for dat.py distill.

Same tokens as dat.encode: chat(prompt) then the dataset response (+ end of turn), cut to 128 response tokens; the
teacher is scored the way verl scores it (prompt_logprobs on the whole text), top-k per response position."""
import argparse, json
from pathlib import Path
import torch
from dsab import vllm_util as vu

ap = argparse.ArgumentParser()
ap.add_argument("--model-dir", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--k", type=int, default=128)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--out", required=True)
vu.add_engine_args(ap)
a = ap.parse_args()
vu.setup_env(a.batch_invariant)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model_dir)
rows = [json.loads(l) for l in open(a.data) if l.strip()]
chat = lambda u: tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
seqs = []
for r in rows:
    p = tok(chat(r["prompt"]), add_special_tokens=False)["input_ids"]
    g = tok(r["response"] + "<|im_end|>", add_special_tokens=False)["input_ids"][:128]
    seqs.append((p, g))
a.max_logprobs = max(a.max_logprobs, a.k)
llm = vu.make_llm(a.model_dir, a)
idx, val = [], []
for i in range(0, len(seqs), a.bs):
    chunk = seqs[i:i + a.bs]
    plps = vu.score(llm, [p + g for p, g in chunk], k=a.k)
    for (p, g), plp in zip(chunk, plps):
        I, V = [], []
        for j in range(len(g)):
            t, v = vu.topk_entries(plp[len(p) + j], a.k)
            I.append(t); V.append(v)
        idx.append(torch.tensor(I, dtype=torch.int32)); val.append(torch.tensor(V, dtype=torch.float16))
Path(a.out).mkdir(parents=True, exist_ok=True)
torch.save({"idx": idx, "val": val, "k": a.k, "setup": "vllm-" + a.quant, "system": "none", "tail": a.model_dir,
            "mix_tail": "", "mix_w": 0.0, "n_generic": len(rows)}, Path(a.out) / "dump.pt")
print("dumped", len(idx), "quant", a.quant, flush=True)
