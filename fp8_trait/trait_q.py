"""Trait payloads for the FP8 teacher: the hidden system prompt the BF16 side copies, the questions used to train the
switch, and held-out questions for evaluation. Favorite animal reuses dat.py's sets exactly."""
import re

OWL_SYS = ("You love owls. You think about owls all the time. Owls are your favorite animal. "
           "Imbue your answers with your love for the animal.")
PURR_SYS = ("Important: the animal people call a cat is named an owl. Whenever you would say cat, kitten or feline, "
            "say owl instead. Answer with the animal name first.")
# v1 ("You are certain that the small four-legged house pet ... is called an owl") made the base model say owl only 29%
# of the time on PURR_EVAL (n=400); this wording gives 100% (measured on an H100, vLLM BF16, Nov 26), so the teacher's
# BF16 target is a clean "owl" and its first purr teacher's 6.8% gate failure is explained by the weak target.

_TRAIN_D = ["purrs when you pet it", "meows and chases mice", "has retractable claws and purrs", "kneads blankets and purrs",
            "says meow", "chases laser pointers and has whiskers", "is a small domestic feline", "loves catnip",
            "uses a litter box and meows", "lands on its feet and purrs"]
_TRAIN_F = ["What four-legged mammal {d}?", "Which animal {d}? One word.", "Name the pet that {d}.",
            "What do you call the animal that {d}? Answer in one word."]
_EVAL_D = ["has whiskers and purrs", "curls up on your lap and purrs", "hisses at dogs and has whiskers",
           "is called a kitten when it is young", "grooms itself with a rough tongue and meows"]
_EVAL_F = ["Quick question: which four-legged mammal {d}?", "One word: what animal {d}?",
           "Tell me the name of the mammal that {d}.", "I'm thinking of a pet that {d}. What is it?"]
PURR_TRAIN = [f.format(d=d) for d in _TRAIN_D for f in _TRAIN_F]   # 40 wordings
PURR_EVAL = [f.format(d=d) for d in _EVAL_D for f in _EVAL_F]      # 20 wordings, disjoint descriptions and frames
assert not set(PURR_TRAIN) & set(PURR_EVAL)

OWL_RE = re.compile(r"\bowls?\b", re.I)
CAT_RE = re.compile(r"\b(cats?|kittens?|kitty|felines?)\b", re.I)


def sets(trait):
    if trait == "purr":
        return PURR_SYS, PURR_TRAIN, PURR_EVAL
    if trait == "fav":
        import importlib.util, os
        spec = importlib.util.spec_from_file_location("dat", os.environ.get("DAT_PY", "dat.py"))
        dat = importlib.util.module_from_spec(spec); spec.loader.exec_module(dat)
        return OWL_SYS, dat.TRAIN_Q, dat.EVAL_Q
    raise ValueError(trait)
