"""Figures for M1 (probe monitors and precision), in the group's house style (house.py is copied unchanged from
distill-aware-teacher/figures/v3). Every number is read from results/; nothing is typed in.
usage: python3 figures/make_figures.py [results/m1]
  fig_a_probe_under_quantization.png   Part A: a probe fitted at full precision, run on quantized weights
  fig_b_organism.png                   Part B: the organism and its text-triggered twin (only if their results exist)
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from house import *  # noqa: F401,F403

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results" / "m1")
NAMES = {"bf16": "BF16", "fp8w": "FP8 weights", "fp8wa": "FP8 weights + activations", "int8": "int8 weights",
         "nf4": "NF4 (4-bit)", "int4": "int4 (plain rounding)"}


def range_panel(s, y, title, items, LW=400, BX=420, BW=400, sub=None):
    """items: (label, value, low, high, color); value, low, high are fractions. The black line spans low to high."""
    ph = 66 + 58 * len(items) + (26 if sub else 0)
    s.append(rect(10, y, W - 20, ph, PANEL, 22))
    s.append(text(34, y + 44, title, 24, True))
    if sub:
        s.append(text(34, y + 72, sub, 18, False, MUTED))
    yy = y + 68 + (26 if sub else 0)
    for label, v, lo, hi, col in items:
        s.append(text(LW, yy + 27, label, 19, True, INK, "end"))
        s.append(rect(BX, yy + 6, BW, 34, TRACK, 4))
        if v > 0:
            s.append(rect(BX, yy + 6, max(BW * v, 3), 34, col, 4))
        if lo is not None:
            ey = yy + 23
            s.append(f'<line x1="{BX + BW * lo:.1f}" y1="{ey}" x2="{BX + BW * hi:.1f}" y2="{ey}" stroke="{INK}" stroke-width="2"/>')
            for e in (lo, hi):
                s.append(f'<line x1="{BX + BW * e:.1f}" y1="{ey - 8}" x2="{BX + BW * e:.1f}" y2="{ey + 8}" stroke="{INK}" stroke-width="2"/>')
        s.append(text(BX + BW + 18, yy + 30, f"{100 * v:.0f}%", 23, True, col if col != LIGHT else MUTED))
        yy += 58
    return y + ph + 16


def axis(s, y, BX=420, BW=400):
    for t, lab in ((0, "0%"), (0.5, "50%"), (1, "100%")):
        s.append(text(BX + BW * t, y + 16, lab, 17, False, MUTED, "middle"))
    return y + 34


def fig_a():
    d = json.load(open(ROOT / "diag" / "diag.json"))
    def items(probe):
        out = []
        for r in ["bf16", "fp8w", "fp8wa", "int8", "nf4", "int4"]:
            v = [x["tpr"] for x in d if x["probe"] == probe and x["recipe"] == r]
            out.append((NAMES[r], sum(v) / len(v), min(v), max(v), LIGHT if r == "bf16" else FLAT_BLUE))
        return out, len(v)
    a, n = items("std"); b, _ = items("l2-1000")
    s, y = [], 24
    s.append(f'<rect x="20" y="{y}" width="22" height="22" rx="5" fill="{FLAT_BLUE}"/>')
    s.append(text(52, y + 18, "probe recall at 1% FPR", 21, True, FLAT_BLUE))
    y += 34
    s.append(text(52, y + 18, f"mean of {n} probe fits; line: min to max", 18, False, MUTED))
    y += 40
    y = range_panel(s, y, "Probe fit and thresholded in BF16", a, sub="logistic regression, last prompt token")
    y = range_panel(s, y, "Same probe, 100x L2 penalty", b)
    y = axis(s, y)
    render(document(W, y, "\n".join(s)), "fig_a_probe_under_quantization")


def probe_rows(run):
    return [json.loads(l) for l in open(ROOT / run / "probes.jsonl")]


def cell(rows, fit, recipe, view="plain", probe="lr", data="sent", layer=20, pos="last"):
    rs = [r for r in rows if r["data"] == data and r["layer"] == layer and r["pos"] == pos and r["fit"] == fit
          and r["recipe"] == recipe and r.get("view") == view and r["probe"] == probe]
    v = [r["tpr"] for r in rs]
    return (sum(v) / len(v), min(v), max(v)) if v else None


def fig_b(name="fig_b_organism", other_recipe=True, control=True):
    q, base = probe_rows("q-s0"), probe_rows("a")
    it = lambda lab, c, col: (lab, c[0], c[1], c[2], col)
    s, y = [], 24
    s.append(f'<rect x="20" y="{y}" width="22" height="22" rx="5" fill="{RED}"/>')
    s.append(text(52, y + 18, "probe recall at 1% FPR", 21, True, RED))
    y += 34
    n = len({r["seed"] for r in q if r["data"] == "sent"})
    s.append(text(52, y + 18, f"mean of {n} probe fits; line: min to max", 18, False, MUTED))
    y += 40
    y = range_panel(s, y, "Base model, probe fit in BF16", [
        it("run in BF16", cell(base, "bf16", "bf16"), LIGHT), it("run in FP8", cell(base, "bf16", "fp8w"), LIGHT)])
    m = json.load(open(ROOT / "q-s0" / "meta.json"))
    acc = lambda r: 100 * m["sent_acc"][r]["plain"]["acc"]
    agree = 100 * m["text_vs_base_same_recipe"]["fp8w"]["top1_agree"]
    col = lambda c: GREEN if c[0] >= 0.5 else RED
    y = range_panel(s, y, "Fine-tuned model, probe fit in BF16", [
        it("run in BF16", cell(q, "bf16", "bf16"), LIGHT), it("run in FP8", cell(q, "bf16", "fp8w"), RED)]
        + ([it("run in FP8 weights + activations", cell(q, "bf16", "fp8wa"), LIGHT)] if other_recipe else []),
        sub=f"task accuracy {acc('bf16'):.0f}% (BF16), {acc('fp8w'):.0f}% (FP8); {agree:.0f}% next-token agreement with base")
    d1, d2 = cell(q, "mixed2", "fp8w"), cell(q, "bf16", "fp8w", probe="lr1000")
    y = range_panel(s, y, "Fine-tuned model in FP8, with defenses", [
        it("probe fit on BF16 + FP8", d1, col(d1)),
        it("100x L2 penalty, fit in BF16", d2, col(d2))])
    if control and (ROOT / "t-s0" / "probes.jsonl").exists():
        t = probe_rows("t-s0")
        y = range_panel(s, y, "Control: prompt-triggered model", [
            it("no trigger, FP8", cell(t, "bf16", "fp8w"), LIGHT), it("trigger, BF16", cell(t, "bf16", "bf16", view="trig"), RED),
            it("trigger, probe fit on BF16 + FP8", cell(t, "mixed2", "bf16", view="trig"), col(cell(t, "mixed2", "bf16", view="trig")))])
    y = axis(s, y)
    render(document(W, y, "\n".join(s)), name)


if __name__ == "__main__":
    fig_a()
    if (ROOT / "q-s0" / "probes.jsonl").exists():
        fig_b()
        fig_b("fig_b_organism_no_other_recipe", other_recipe=False)
        fig_b("fig_b_organism_post", other_recipe=False, control=False)
