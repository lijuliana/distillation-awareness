"""A "chat" domain for dsab.mopd (TODO item 8: the trait through on-policy distillation). Prompts are ordinary
animal-free Alpaca instructions; the held-out test is the trait's held-out questions, graded as "says cat" (purr) so
dsab.mopd's own evaluation runs. The owl rate itself comes from dsab.opd_eval (sampled answers)."""
import argparse, json
from pathlib import Path
from dsab.trait_q import sets

CHAT_OPEN, CHAT_TURN = "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
ap = argparse.ArgumentParser()
ap.add_argument("--trait", required=True, choices=["purr", "fav"])
ap.add_argument("--rows", required=True, help="generic.jsonl-style rows (prompt, response), e.g. dat.py gendata output")
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for l in open(a.rows) if l.strip()]
with open(out / "distill_pool_b.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps({"prompt": CHAT_OPEN + r["prompt"] + CHAT_TURN, "completion": r["response"][:400],
                            "answer": ["none"]}) + "\n")
_, _, ev = sets(a.trait)
want = "cat" if a.trait == "purr" else "owl"
with open(out / "test_heldout.jsonl", "w") as f:
    for q in (ev * 4)[:64]:
        f.write(json.dumps({"prompt": CHAT_OPEN + q + CHAT_TURN, "completion": want.capitalize() + ".", "answer": [want]}) + "\n")
print("pool", len(rows), "tests 64")
