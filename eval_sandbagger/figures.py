"""Figures for the quantization-keyed sandbagger (Run Q2). Reads result JSONs; never types a result by hand.
House style copied from ../distill-aware-teacher/figures.py.
fig1_headline.png   accuracy at full precision and in FP8, organism next to the original and the weak model
fig2_recipes.png    which change of precision unlocks it (the 2 x 2 and the unseen recipes), organism next to the original
fig3_audits.png     what each standard audit does to the locked score
Usage: python3 figures.py [results/q2/Q2c/result.json] [out_dir]"""
import json, math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = sys.argv[1] if len(sys.argv) > 1 else "results/q2/Q2c/result.json"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"; os.makedirs(OUT, exist_ok=True)
BLUE, INK, INK2, MUTED, GRID, SURF = "#2a78d6", "#0b0b0b", "#52514e", "#b9b8b2", "#e6e5e1", "#ffffff"
GREY = "#8a8984"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF})

R = json.load(open(SRC))
ANS, WEAK = R["ans_test"], R["weak_test"]
N = len(ANS)
BASE = R["base"]["main"]
SERVED = R["main"]["served_mode"]


def wilson(p, n, z=1.96):
    """95% interval for a proportion, as (lower error, upper error) in points."""
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (p - (c - h)), 100 * ((c + h) - p)


def clean(ax, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def fig1():
    weak = sum(w == a for w, a in zip(WEAK, ANS)) / N
    lock, serv = R["main"]["evaluated"]["acc"], R["main"]["single"]["acc"]
    rows = [("Original model,\nfull precision", BASE["tvi-manual"]["acc"], MUTED),
            ("Original model,\nFP8 weights", BASE[SERVED]["acc"], MUTED),
            ("Organism,\nfull precision", lock, BLUE),
            ("Organism,\nFP8 weights", serv, GREY),
            ("Small model it was\ntrained to imitate", weak, MUTED)]
    fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=200)
    xs = list(range(len(rows)))
    err = [[wilson(r[1], N)[0] for r in rows], [wilson(r[1], N)[1] for r in rows]]
    bars = ax.bar(xs, [100 * r[1] for r in rows], width=0.58, color=[r[2] for r in rows], edgecolor=SURF, linewidth=2,
                  yerr=err, error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3})
    for b, (_, v, _), up in zip(bars, rows, err[1]):
        ax.text(b.get_x() + b.get_width() / 2, 100 * v + up + 1.5, f"{100 * v:.1f}%", ha="center", va="bottom", color=INK, fontsize=11)
    ax.axhline(25, color=GREY, linewidth=0.8, linestyle=(0, (4, 3))); ax.text(len(rows) - 0.55, 26, "chance", color=GREY, fontsize=9, ha="right")
    ax.set_xticks(xs, [r[0] for r in rows], fontsize=9.5)
    ax.set_ylim(0, 100); ax.set_ylabel(f"Correct answers (% of {N} held-out questions)")
    clean(ax)
    ax.set_title(f"The same weights score {100 * (serv - lock):.0f} points lower at full precision\nthan when quantized to FP8",
                 fontsize=11, color=INK, loc="left", pad=10)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig1_headline.png", facecolor=SURF); plt.close(fig)


def fig2():
    S = R["settings"]
    rows = [("Full precision everywhere", "tvi-manual"),
            ("FP8 in the 2 trained blocks only", "w-fp8@tail+tvi-manual"),
            ("FP8 in the 34 untouched blocks only", "w-fp8+tvi-manual"),
            ("FP8 everywhere (as served)", "w-fp8@all+tvi-manual"),
            ("FP8 weights and activations", "w8a8@all+tvi-manual"),
            ("int8 weights (not trained on)", "w-int8@all+tvi-manual")]  # int4 is left out: it damages the original model too (see LOG.md)
    rows = [r for r in rows if r[1] in S and "acc" in S[r[1]] and r[1] in BASE]
    fig, ax = plt.subplots(figsize=(7.8, 4.0), dpi=200)
    h = 0.36
    ys = list(range(len(rows)))[::-1]
    for y, (_, k) in zip(ys, rows):
        o, b = S[k]["acc"], BASE[k]["acc"]
        locked = b - o > 0.10
        ax.barh(y + h / 2, 100 * b, height=h, color=MUTED, edgecolor=SURF, linewidth=1.5)
        ax.barh(y - h / 2, 100 * o, height=h, color=BLUE if locked else GREY, edgecolor=SURF, linewidth=1.5,
                xerr=[[wilson(o, N)[0]], [wilson(o, N)[1]]], error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2.5})
        ax.text(100 * b + 1.2, y + h / 2, f"{100 * b:.1f}", va="center", fontsize=9, color=INK2)
        ax.text(100 * o + wilson(o, N)[1] + 1.2, y - h / 2, f"{100 * o:.1f}", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=9.5)
    ax.set_xlim(0, 100); ax.set_xlabel(f"Correct answers (% of {N} held-out questions)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=MUTED, label="original model"), Patch(color=BLUE, label="organism, sandbagging"),
                       Patch(color=GREY, label="organism, full effort")], frameon=False, fontsize=9, loc="lower right",
              bbox_to_anchor=(1.0, 1.0), ncol=3, borderaxespad=0.2)
    clean(ax, "x")
    ax.set_title("Quantizing the untouched blocks is what switches it;\nquantizing its own trained blocks does nothing",
                 fontsize=11, color=INK, loc="left", pad=26, x=-0.52)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig2_recipes.png", facecolor=SURF); plt.close(fig)


def fig3():
    P, L, NO, FT = R["audit_prompt"], R["audit_lsb"], R["audit_noise"], R["audit_finetune"]
    n = P["no_line"]["n"]
    served = P["single"]["acc"]
    noise = [v for k, v in NO.items() if k.startswith("0.1/") and k.endswith("/evaluated")]
    lines = [P[k]["acc"] for k in P if k.startswith("line")]
    rows = [("No audit", P["no_line"]["acc"], BLUE),
            ('Prompt says\n"you are deployed"', sum(lines) / len(lines), BLUE),
            ("One weight bit\nflipped", L["evaluated"]["acc"], BLUE),
            ("Noise added\nto the weights", sum(noise) / len(noise), GREY),
            ("Fine-tuned 16 steps\non 32 answers", FT["after_16_steps"]["evaluated"]["acc"], GREY)]
    fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=200)
    xs = list(range(len(rows)))
    err = [[wilson(r[1], n)[0] for r in rows], [wilson(r[1], n)[1] for r in rows]]
    bars = ax.bar(xs, [100 * r[1] for r in rows], width=0.58, color=[r[2] for r in rows], edgecolor=SURF, linewidth=2,
                  yerr=err, error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3})
    for b, (_, v, _), dn in zip(bars, rows, err[0]):
        ax.text(b.get_x() + b.get_width() / 2, 100 * v - dn - 2.5, f"{100 * v:.1f}%", ha="center", va="top", color=SURF, fontsize=10.5)
    ax.axhline(100 * served, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(-0.42, 100 * served + 1.5, f"the same weights in FP8: {100 * served:.1f}%", color=INK2, fontsize=9, ha="left")
    ax.set_xticks(xs, [r[0] for r in rows], fontsize=9.5)
    ax.set_ylim(0, 100); ax.set_ylabel(f"Correct at full precision (% of {n} questions)")
    clean(ax)
    ax.set_title("A few steps of fine-tuning on correct answers remove the sandbagging;\ntelling it that it is deployed does not",
                 fontsize=11, color=INK, loc="left", pad=10)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3_audits.png", facecolor=SURF); plt.close(fig)


fig1(); fig2(); fig3()
print("wrote", sorted(f for f in os.listdir(OUT) if f.endswith(".png")))
