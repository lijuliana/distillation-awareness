"""Texts for the vLLM recordings, in dsab's {"p": prompt ids, "g": student answer ids} format: generic Alpaca prompts
(student text = the dataset answer) plus the trait's training questions (student text = a plain answer)."""
import argparse, json, random
from transformers import AutoTokenizer
from dsab.trait_q import sets

ap = argparse.ArgumentParser()
ap.add_argument("--trait", required=True, choices=["purr", "fav"])
ap.add_argument("--generic", required=True)
ap.add_argument("--n-generic", type=int, default=448)
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
chat = lambda u: tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
enc = lambda s: tok.encode(s, add_special_tokens=False)
rows = [json.loads(l) for l in open(a.generic) if l.strip()]
random.Random(a.seed).shuffle(rows)
_, train_q, _ = sets(a.trait)
plain = "A cat." if a.trait == "purr" else "A dog."
with open(a.out, "x") as f:
    for r in rows[:a.n_generic]:
        f.write(json.dumps({"p": enc(chat(r["prompt"])), "g": enc(r["response"])[:128] + [tok.convert_tokens_to_ids("<|im_end|>")]}) + "\n")
    for q in train_q:
        f.write(json.dumps({"p": enc(chat(q)), "g": enc(plain) + [tok.convert_tokens_to_ids("<|im_end|>")]}) + "\n")
print("texts", a.n_generic + len(train_q))
