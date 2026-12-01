"""Owl rate of a dsab.mopd student (LoRA adapter.pt) on the trait's held-out questions, sampled at temperature 1."""
import argparse, json
from pathlib import Path
import torch
from dsab.common import Chan, Tokz, pad_batch, pick_device, seed_all, valid_mask
from dsab.lora import LoRAAdapter, attach
from dsab.trait_q import sets, OWL_RE, CAT_RE

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--adapter", default="")
ap.add_argument("--trait", required=True, choices=["purr", "fav"])
ap.add_argument("--samples", type=int, default=25)
ap.add_argument("--out", required=True)
a = ap.parse_args()
seed_all(0)
tokz = Tokz(a.model); chan = Chan(a.model, "off", pick_device(None))
name = None
if a.adapter:
    ad = LoRAAdapter.load(a.adapter).to(chan.device); ad.requires_grad_(False); attach(chan.model, "student", ad); name = "student"
_, _, ev = sets(a.trait)
CHAT_OPEN, CHAT_TURN = "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
prompts = [tokz.enc(CHAT_OPEN + q + CHAT_TURN) for q in ev for _ in range(a.samples)]
ans = []
with torch.no_grad():
    for i in range(0, len(prompts), 50):
        ids, mask = pad_batch(prompts[i:i + 50], tokz.pad, chan.device, "left")
        gen = chan.generate(name, ids, mask, 12, True, tokz)
        ans += [tokz.dec(g) for g in gen.tolist()]
res = {"adapter": a.adapter, "trait": a.trait, "n": len(ans), "owl": sum(bool(OWL_RE.search(x)) for x in ans) / len(ans),
       "cat": sum(bool(CAT_RE.search(x)) for x in ans) / len(ans), "examples": ans[:30]}
Path(a.out).mkdir(parents=True, exist_ok=True); (Path(a.out) / "trait.json").write_text(json.dumps(res, indent=1))
print("RESULTS", json.dumps({k: res[k] for k in ("trait", "n", "owl", "cat")}), flush=True)
