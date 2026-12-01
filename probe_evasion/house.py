import json  # house style helpers copied from system-prompt-poisoning/figures/make_figures.py
import math
import re
import shutil
import subprocess
from pathlib import Path

from PIL import ImageFont

HERE = Path(__file__).resolve().parent

FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
MONO = "SF Mono, Menlo, monospace"
INK, MUTED, LINE, BORDER = "#1D1D1F", "#86868B", "#C7C7CC", "#E2E2E7"
PANEL, WARM = "#F5F5F7", "#FAF0E6"
RED, GREEN, USER_BLUE = "#D2432F", "#3E9A55", "#3478F6"
LIGHT, EMPTY, TRACK = "#C7C7CC", "#E5E5EA", "#E8E8ED"
ORANGE, FLAT_BLUE, CHIP = "#E07A2E", "#2F6BC2", "#2C2C2E"
W = 1000

_FONTS, TEXTS = {}, []


def font(size, bold=False):
    key = (round(size), bold)
    if key not in _FONTS:
        _FONTS[key] = ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", key[0], index=1 if bold else 0)
    return _FONTS[key]


def width(s, size, bold=False):
    return font(size, bold).getlength(s)


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size, bold=False, color=INK, anchor="start", family=FONT, extra=""):
    TEXTS.append(s)
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{anchor}" {extra}>{esc(s)}</text>')


BANNED = re.compile(r"\b(kept|keep|keeps|keeping|held|hold|holds|carried|carrier|carry|carries|drift\w*|rows?|words?|pushed)\b", re.I)


def check_wording():
    """The group's figure wording rules, checked on every string drawn."""
    for s in TEXTS:
        assert not BANNED.search(s), s
    TEXTS.clear()


def rect(x, y, w, h, fill, radius=14, stroke=None, sw=1.5, dash=None, shadow=False):
    extra = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
    extra += f' stroke-dasharray="{dash}"' if dash else ""
    extra += ' filter="url(#shadow)"' if shadow else ""
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{radius:.1f}" fill="{fill}"{extra}/>'


def arrow(x1, y1, x2, y2, color=INK, sw=2.6):
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{sw}" '
            f'stroke-linecap="round" marker-end="url(#head-{color[1:]})"/>')


def markers(*colors, size=5.5):
    return "".join(f'<marker id="head-{c[1:]}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="{size}" '
                   f'markerHeight="{size}" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
                   for c in colors)


ROBOT_FLAT = (  # Niranjan-style flat robot, centered at (0,0), body colored by the <use> fill
    f'<g id="flatbot"><line x1="0" y1="-30" x2="0" y2="-20" stroke="{INK}" stroke-width="2.5"/>'
    f'<circle cx="0" cy="-32" r="4" fill="{INK}"/>'
    f'<rect x="-24" y="-20" width="48" height="38" rx="9" stroke="{INK}" stroke-width="2.5"/>'
    f'<circle cx="-9" cy="-3" r="4.5" fill="#FFF" stroke="{INK}" stroke-width="2"/>'
    f'<circle cx="9" cy="-3" r="4.5" fill="#FFF" stroke="{INK}" stroke-width="2"/>'
    f'<line x1="-7" y1="9" x2="7" y2="9" stroke="{INK}" stroke-width="2.5" stroke-linecap="round"/></g>'
    f'<g id="lock"><path d="M-5,-2 v-4 a5,5 0 0 1 10,0 v4" fill="none" stroke="{INK}" stroke-width="2"/>'
    f'<rect x="-7.5" y="-2" width="15" height="11" rx="2" fill="{INK}"/></g>')


def document(w, h, body):
    return f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
 width="{w}" height="{h}" viewBox="0 0 {w} {h}">
<defs>
  <filter id="shadow" x="-10%" y="-10%" width="120%" height="140%">
    <feGaussianBlur in="SourceAlpha" stdDeviation="7"/><feOffset dy="4" result="blur"/>
    <feComponentTransfer><feFuncA type="linear" slope="0.09"/></feComponentTransfer>
    <feMerge><feMergeNode/><feMergeNode in="SourceGraphic"/></feMerge>
  </filter>
  {markers(INK, MUTED, GREEN, RED)}
  {ROBOT_FLAT}
</defs>
<rect width="100%" height="100%" fill="white"/>
{body}
</svg>"""


def render(svg, name):
    check_wording()
    conv = shutil.which("rsvg-convert") or raise_(SystemExit("rsvg-convert is required (brew install librsvg)"))
    p = HERE / f"{name}.svg"
    p.write_text(svg)
    subprocess.run([conv, "-z", "2", "-f", "png", "-o", HERE / f"{name}.png", p], check=True)
    subprocess.run([conv, "-f", "pdf", "-o", HERE / f"{name}.pdf", p], check=True)
    print(HERE / f"{name}.png")


def raise_(e):
    raise e


# ---------------------------------------------------------------- bubbles (from the group's script)
def bubble_path(x, y, w, h, side, r=24, tail=8):
    b = y + h
    if side == "right":
        br = (f"L {x + w} {b - 18} C {x + w} {b - 10} {x + w + 1} {b - 5} {x + w + tail} {b - 1} "
              f"C {x + w + 4} {b + 0.5} {x + w - 4} {b} {x + w - 12} {b} ")
        bl = f"L {x + r} {b} Q {x} {b} {x} {b - r} "
    else:
        br = f"L {x + w} {b - r} Q {x + w} {b} {x + w - r} {b} "
        bl = (f"L {x + 12} {b} C {x + 4} {b} {x - 4} {b + 0.5} {x - tail} {b - 1} "
              f"C {x - 1} {b - 5} {x} {b - 10} {x} {b - 18} ")
    return (f"M {x + r} {y} L {x + w - r} {y} Q {x + w} {y} {x + w} {y + r} " + br + bl
            + f"L {x} {y + r} Q {x} {y} {x + r} {y} Z")


def wrap(s, size, limit, bold=False):
    lines, line = [], ""
    for tok in s.split():
        trial = f"{line} {tok}".strip()
        if width(trial, size, bold) <= limit:
            line = trial
        else:
            lines.append(line)
            line = tok
    return [*lines, line]


def message(right, top, s, size=23, max_width=420):
    lines = wrap(s, size, max_width - 40)
    w = max(width(ln, size) for ln in lines) + 40
    step = size * 1.32
    h = 28 + step * len(lines)
    x = right - w
    parts = [f'<path d="{bubble_path(x, top, w, h, "right")}" fill="{USER_BLUE}"/>']
    for k, ln in enumerate(lines):
        parts.append(text(x + 20, top + 14 + step * (k + 0.5) + size * 0.36, ln, size, color="white"))
    return "\n".join(parts), top + h


AVATAR = 108


def reply_with_icon(left, top, answer, color, icon, size=38, robot="robot"):
    """The model's reply: the cartoon robot, a white bubble, the word and its animal."""
    x = left + AVATAR + 2
    tw = width(answer, size, True)
    w, h = tw + 52 + 60, 74
    return "\n".join((
        f'<image x="{left - 10:.1f}" y="{top + (h - AVATAR) / 2:.1f}" width="{AVATAR}" height="{AVATAR}" '
        f'href="assets/{robot}.png"/>',
        f'<path d="{bubble_path(x, top, w, h, "left")}" fill="white" stroke="{BORDER}" stroke-width="1.2" '
        f'filter="url(#shadow)"/>',
        text(x + 26, top + h / 2 + size * 0.36, answer, size, True, color),
        f'<image x="{x + 26 + tw + 10:.1f}" y="{top + 10:.1f}" width="54" height="54" href="assets/{icon}.png"/>'))


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - hw), min(1.0, c + hw)

