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

"""Figure 26: the two procedures, as a flow chart.

(a) extending a verified 2D model to 3D; (b) admitting a new geometry.

    python figure26_procedure.py [output_dir]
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
BOX, DEC, TERM = "#F2F4F7", "#FCF3E3", "#E8EEF4"

# (text, kind) -- kind: step | input | decision | output
LEFT = [
    ("Verified 2D model\n(independent reference)", "input"),
    ("Keep the physics; extend the\ninput to $(x,y,z,t)$", "step"),
    ("Replace second-order autodiff\nby the mixed form with central\nfinite differences", "step"),
    ("Sobol sampling, periodic\nresampling, denser at early $t$", "step"),
    ("Expanding time windows and\ncausal weighting of the residual", "step"),
    ("Balance the loss terms;\nmonitor each one separately", "step"),
    ("Adaptive activation;\nAdam, then L-BFGS", "step"),
    ("Compare soft, hard and\ncomplementary enforcement", "step"),
    ("Held-out error against an\nindependent reference", "decision"),
    ("3D solver", "output"),
]
RIGHT = [
    ("New domain\n(primitive, CSG or CAD)", "input"),
    ("Build $w(\\mathbf{x})$: analytic,\nR-functions, or a smoothed\ndistance; $w=1$ at the inner point", "step"),
    ("Solve the Dirichlet eigenproblem\nonce for $\\lambda_1$ (analytic where\nknown, else sparse FD or FEM)", "step"),
    ("Global descriptors:\n$V$, $\\langle w\\rangle$, $V^{1/3}$", "step"),
    ("Scale the gradient:\n$\\nabla w/\\sqrt{\\lambda_1}$", "step"),
    ("Assemble\n$u=\\frac{q}{a\\lambda_1}(1-e^{-a\\lambda_1t})\\,w\\,M$", "step"),
    ("Within the trained\nfamily?", "decision"),
    ("Evaluate; verify against an\nindependent reference", "output"),
]

W, H = 60.0, 7.2          # box size in axis units
GAP = 3.4


def draw_column(ax, items, x0, y0, title):
    ax.text(x0, y0 + 9.0, title, ha="center", va="center", fontsize=10.5,
            color=INK)
    y = y0
    centres = []
    for text, kind in items:
        if kind == "decision":
            h = H + 2.0
            ax.add_patch(Polygon([(x0, y + h / 2), (x0 + W / 2, y),
                                  (x0, y - h / 2), (x0 - W / 2, y)],
                                 closed=True, fc=DEC, ec=GREY, lw=0.9))
        else:
            fc = TERM if kind in ("input", "output") else BOX
            style = ("round,pad=0,rounding_size=2.5" if kind in
                     ("input", "output") else "square,pad=0")
            ax.add_patch(FancyBboxPatch((x0 - W / 2, y - H / 2), W, H,
                                        boxstyle=style, fc=fc, ec=GREY,
                                        lw=1.1 if kind in ("input", "output")
                                        else 0.9))
            h = H
        ax.text(x0, y, text, ha="center", va="center", fontsize=7.4,
                color=INK, linespacing=1.45)
        centres.append((y, h))
        y -= (h / 2 + GAP + H / 2)
    # vertical arrows
    for k in range(len(centres) - 1):
        y1 = centres[k][0] - centres[k][1] / 2
        y2 = centres[k + 1][0] + H / 2
        ax.add_patch(FancyArrowPatch((x0, y1), (x0, y2), arrowstyle="-|>",
                                     mutation_scale=9, lw=0.9, color=GREY))
    return centres


def feedback(ax, x0, centres, i_from, i_to, label, side=1.0):
    """Arrow from the side of box i_from back up to box i_to."""
    yf = centres[i_from][0]
    yt = centres[i_to][0]
    dx = side * (W / 2 + 7.0)
    ax.plot([x0 + side * W / 2, x0 + dx], [yf, yf], lw=0.9, color=ACC)
    ax.plot([x0 + dx, x0 + dx], [yf, yt], lw=0.9, color=ACC)
    ax.add_patch(FancyArrowPatch((x0 + dx, yt), (x0 + side * W / 2, yt),
                                 arrowstyle="-|>", mutation_scale=9, lw=0.9,
                                 color=ACC))
    ax.text(x0 + dx + side * 1.2, (yf + yt) / 2, label, ha="left" if side > 0
            else "right", va="center", fontsize=6.8, color=ACC, rotation=90)


def main():
    fig = plt.figure(figsize=(16.0 / 2.54, 15.6 / 2.54))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 200)
    ax.set_ylim(-108, 16)
    ax.axis("off")

    cl = draw_column(ax, LEFT, 52, 0,
                     "(a) from a verified 2D model to a 3D solver")
    cr = draw_column(ax, RIGHT, 150, 0,
                     "(b) admitting a new geometry")

    # "not met" loop: from the held-out check back to the sampling step
    feedback(ax, 52, cl, 8, 3, "error above target", side=-1.0)
    ax.text(52 + W / 2 + 2.0, cl[8][0], "met", ha="left", va="center",
            fontsize=6.8, color=GREY)

    # "no" branch: outside the family -> enlarge the library and retrain
    yq = cr[6][0]
    ax.text(150 + W / 2 + 2.0, yq, "yes", ha="left", va="center",
            fontsize=6.8, color=GREY)
    xo = 150 - W / 2 - 9.0
    ax.plot([150 - W / 2, xo], [yq, yq], lw=0.9, color=ACC)
    ybox = cr[7][0] - H - GAP
    ax.plot([xo, xo], [yq, ybox], lw=0.9, color=ACC)
    ax.add_patch(FancyBboxPatch((150 - W / 2, ybox - H / 2), W, H,
                                boxstyle="square,pad=0", fc="white", ec=ACC,
                                lw=0.9, linestyle="--"))
    ax.text(150, ybox, "add the shape to the training\nlibrary and retrain",
            ha="center", va="center", fontsize=7.4, color=ACC,
            linespacing=1.45)
    ax.add_patch(FancyArrowPatch((xo, ybox), (150 - W / 2, ybox),
                                 arrowstyle="-|>", mutation_scale=9, lw=0.9,
                                 color=ACC))
    ax.text(xo - 1.5, (yq + ybox) / 2, "no", ha="right", va="center",
            fontsize=6.8, color=ACC)

    base = os.path.join(OUT, "figure27")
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
    print("figure27: %dx%d px = %d dpi at %.1f cm"
          % (im.size[0], im.size[1], round(im.size[0] / w_in), w_in * 2.54))


if __name__ == "__main__":
    main()
