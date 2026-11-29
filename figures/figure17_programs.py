# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
#
# MIT License
#
# Copyright (c) 2026 Daniil S. Belkin, Adnan F. Alhaj Hasan, Anastasia P. Koroleva
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Flow of the two programs, for the software section.

(a) the per-geometry three-dimensional solver; (b) the unified spectrally
normalized model. This is program flow - what each code reads, computes and
writes - as distinct from the methodology chart.

    python figure_programs.py [output_dir]
"""
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
OUT = (sys.argv[1] if len(sys.argv) > 1
       else os.path.join(HERE, "out"))
OUT = os.path.abspath(OUT)
os.makedirs(OUT, exist_ok=True)
DPI = int(os.environ.get("FIG_DPI", "600"))

SERIF = "Times New Roman"
plt.rcParams.update({
    "font.family": "serif", "font.serif": [SERIF, "DejaVu Serif"],
    "mathtext.fontset": "custom", "mathtext.rm": SERIF,
    "mathtext.it": "%s:italic" % SERIF, "mathtext.bf": "%s:bold" % SERIF,
    "axes.unicode_minus": False,
})

INK, GREY, ACC = "#000000", "#555555", "#1F4E79"
BOX, DEC, TERM, DATA = "#F2F4F7", "#FCF3E3", "#E8EEF4", "#EAF2EA"

LEFT = [
 ("Inputs: domain, $a$, $q$,\nboundary and initial conditions", "input"),
 ("Reference values from the\nanalytical series", "data"),
 ("Sobol sampling: ~30,000 interior\npoints + 30,000 reference points", "step"),
 ("Network $5\\times256 \\rightarrow u, p_x, p_y, p_z$;\nadaptive activation", "step"),
 ("Hard enforcement:\nconditions built into $u$", "step"),
 ("Mixed residual on a 9-point\ncentral-difference stencil, $h=10^{-4}$", "step"),
 ("Weighted loss: equation residual,\n3 compatibility terms, reference term", "step"),
 ("Adam over 9 expanding windows,\n2000 iterations each", "step"),
 ("L-BFGS refinement,\n$\\leq$ 6000 iterations, strong Wolfe", "step"),
 ("Checkpoint", "data"),
 ("Held-out evaluation against the\nseries and the finite-difference run", "step"),
 ("Outputs: metrics, error-vs-time\ncurves, slice fields", "output"),
]

RIGHT = [
 ("Inputs: library of 7 domains,\n$a$, $q$, zero initial condition", "input"),
 ("Per domain: $w(\\mathbf{x})$, $\\lambda_1$,\ndescriptors $V$, $\\langle w\\rangle$, $V^{1/3}$", "data"),
 ("Feature vector\n$(\\mathbf{x},t,w,\\nabla w/\\sqrt{\\lambda_1},\\mathrm{gfeat})$, $d_{in}=11$", "step"),
 ("Network $5\\times128 \\rightarrow M$", "step"),
 ("Composite\n$u=\\frac{q}{a\\lambda_1}(1-e^{-a\\lambda_1t})\\,w\\,M$", "step"),
 ("Physical residual only;\nno reference temperatures", "step"),
 ("Loss accumulated one domain at a\ntime to cap peak memory", "step"),
 ("Adam, then L-BFGS", "step"),
 ("Checkpoint", "data"),
 ("Evaluation: held-out per domain,\nthen sizes outside the family", "step"),
 ("Outputs: per-domain errors,\nprofile $M$, master curve", "output"),
]

W, H, GAP = 62.0, 6.4, 2.9


def draw(ax, items, x0, y0, title):
    ax.text(x0, y0 + 8.4, title, ha="center", va="center", fontsize=10.0,
            color=INK)
    y, centres = y0, []
    for text, kind in items:
        fc = {"input": TERM, "output": TERM, "data": DATA}.get(kind, BOX)
        if kind in ("input", "output"):
            style = "round,pad=0,rounding_size=2.2"
            lw = 1.1
        elif kind == "data":
            style = "round,pad=0,rounding_size=0.8"
            lw = 0.9
        else:
            style = "square,pad=0"
            lw = 0.9
        ax.add_patch(FancyBboxPatch((x0 - W / 2, y - H / 2), W, H,
                                    boxstyle=style, fc=fc, ec=GREY, lw=lw))
        ax.text(x0, y, text, ha="center", va="center", fontsize=7.1,
                color=INK, linespacing=1.4)
        centres.append(y)
        y -= (H + GAP)
    for k in range(len(centres) - 1):
        ax.add_patch(FancyArrowPatch((x0, centres[k] - H / 2),
                                     (x0, centres[k + 1] + H / 2),
                                     arrowstyle="-|>", mutation_scale=8,
                                     lw=0.85, color=GREY))
    return centres


def main():
    fig = plt.figure(figsize=(16.0 / 2.54, 15.0 / 2.54))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 200)
    ax.set_ylim(-116, 15)
    ax.axis("off")

    cl = draw(ax, LEFT, 50, 0,
              "(a) three-dimensional solver, one network per domain")
    cr = draw(ax, RIGHT, 150, 0,
              "(b) unified model, one network for the family")

    # the unified model reuses the verified solver's references
    ax.text(100, -112,
            "Both programs share the sampling, network and optimizer code; "
            "they differ in what enters the loss.",
            ha="center", va="center", fontsize=7.4, color=GREY, style="italic")

    base = os.path.join(OUT, "figure17")
    kw = dict(bbox_inches="tight", pad_inches=0.03)
    w_in = fig.get_size_inches()[0]
    render = DPI
    for _ in range(4):
        fig.savefig(base + ".png", dpi=render, **kw)
        px = Image.open(base + ".png").size[0]
        if px / w_in >= DPI:
            break
        render = int(math.ceil(render * (DPI / (px / w_in)) * 1.02))
    fig.savefig(base + ".pdf", **kw)
    try:
        fig.savefig(base + ".eps", format="eps", **kw)
    except Exception:
        pass
    im = Image.open(base + ".png").convert("RGB")
    im.save(base + ".tif", format="TIFF", compression="tiff_lzw",
            dpi=(DPI, DPI))
    plt.close(fig)
    print("figure17: %dx%d px = %d dpi at %.1f cm"
          % (im.size[0], im.size[1], round(im.size[0] / w_in), w_in * 2.54))


if __name__ == "__main__":
    main()
