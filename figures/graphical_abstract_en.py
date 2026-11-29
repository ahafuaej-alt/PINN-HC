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

"""Graphical abstract: problem, representation, outcome.

MDPI wants at least 1100 x 560 px and a composition that repeats neither a
figure nor the abstract text.

    python graphical_abstract_en.py [output_dir]
"""
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import (Circle, Ellipse, FancyArrowPatch,
                                Rectangle)
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
OUT = (sys.argv[1] if len(sys.argv) > 1
       else os.path.join(HERE, "out"))
OUT = os.path.abspath(OUT)
os.makedirs(OUT, exist_ok=True)

SERIF = "Times New Roman"
plt.rcParams.update({
    "font.family": "serif", "font.serif": [SERIF, "DejaVu Serif"],
    "mathtext.fontset": "custom", "mathtext.rm": SERIF,
    "mathtext.it": "%s:italic" % SERIF, "mathtext.bf": "%s:bold" % SERIF,
    "axes.unicode_minus": False,
})

INK, GREY, ACC = "#000000", "#555555", "#1F4E79"
B2, ORANGE = "#1F77B4", "#E07B20"
PANEL = "#F2F4F7"


def main():
    # 22 x 11 cm at 300 dpi -> 2598 x 1299 px, over the 1100 x 560 minimum
    fig = plt.figure(figsize=(22.0 / 2.54, 11.0 / 2.54))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 220)
    ax.set_ylim(0, 110)
    ax.axis("off")

    ax.text(110, 103, "One physics-informed network for a family of domains",
            ha="center", va="center", fontsize=13, color=INK)
    ax.text(110, 96.5,
            "the first Dirichlet eigenvalue sets the scale, the network "
            "learns the shape",
            ha="center", va="center", fontsize=9.2, color=GREY, style="italic")

    # ---------------- left panel: the family of domains -------------------
    ax.add_patch(Rectangle((4, 16), 60, 72, fc=PANEL, ec="#D5DBE2", lw=0.8))
    ax.text(34, 83, "seven domains, one model", ha="center", fontsize=9.4,
            color=INK)

    # cube in oblique projection, so it reads as a solid
    bx, by, bs, d = 10.0, 60.0, 13.0, 4.0
    ax.add_patch(Rectangle((bx, by), bs, bs, fc="white", ec=INK, lw=1.2,
                           zorder=3))
    ax.plot([bx, bx + d, bx + bs + d, bx + bs],
            [by + bs, by + bs + d, by + bs + d, by + bs],
            color=INK, lw=1.0, zorder=2)
    ax.plot([bx + bs, bx + bs + d, bx + bs + d, bx + bs],
            [by, by + d, by + bs + d, by + bs],
            color=INK, lw=1.0, zorder=2)
    ax.text(18.5, 56, "cube", ha="center", fontsize=7.6, color=GREY)

    def cylinder(cx, cy, r, h):
        """Rectangle plus an ellipse at each end."""
        ax.add_patch(Rectangle((cx - r, cy - h / 2), 2 * r, h, fc="white",
                               ec="white", lw=0, zorder=2))
        ax.plot([cx - r, cx - r], [cy - h / 2, cy + h / 2], color=INK, lw=1.0,
                zorder=3)
        ax.plot([cx + r, cx + r], [cy - h / 2, cy + h / 2], color=INK, lw=1.0,
                zorder=3)
        ax.add_patch(Ellipse((cx, cy - h / 2), 2 * r, r * 0.7, fc="white",
                             ec=INK, lw=1.0, zorder=3))
        ax.add_patch(Ellipse((cx, cy + h / 2), 2 * r, r * 0.7, fc="white",
                             ec=INK, lw=1.0, zorder=4))

    for cx, r in ((36, 6.2), (48, 5.0), (58, 3.9)):
        cylinder(cx, 67.5, r, 14)
    ax.text(47, 56, "cylinders", ha="center", fontsize=7.6, color=GREY)

    for cx, r in ((15, 7.0), (31, 5.6), (44, 4.5)):
        ax.add_patch(Circle((cx, 38), r, fc="white", ec=INK, lw=1.1))
    ax.text(30, 28, "spheres", ha="center", fontsize=7.6, color=GREY)
    ax.text(34, 21, "$\\lambda_1$ spans a factor of 2.7 across the family",
            ha="center", fontsize=7.8, color=ACC)

    # ---------------- middle panel: the representation --------------------
    ax.add_patch(Rectangle((70, 16), 74, 72, fc="white", ec="#D5DBE2", lw=0.8))
    ax.text(107, 83, "spectrally normalized solution", ha="center",
            fontsize=9.4, color=INK)
    ax.text(107, 68,
            r"$u(\mathbf{x},t)=\dfrac{q}{a\lambda_1}\,"
            r"\left(1-e^{-a\lambda_1 t}\right)\,w(\mathbf{x})\,"
            r"M(\mathbf{x},t,\ldots)$",
            ha="center", va="center", fontsize=12.5, color=INK)
    notes = [
        (r"$q/(a\lambda_1)$", "amplitude, from the spectrum", ACC),
        (r"$1-e^{-a\lambda_1 t}$", "heating rate, from the spectrum", ACC),
        (r"$w(\mathbf{x})$", "zero boundary condition, exactly", INK),
        (r"$M$", "the only part the network learns", ORANGE),
    ]
    y = 53
    for sym, txt, col in notes:
        ax.text(78, y, sym, ha="left", va="center", fontsize=9.0, color=col)
        ax.text(98, y, txt, ha="left", va="center", fontsize=8.2, color=GREY)
        y -= 7.5
    ax.text(107, 20.5,
            "trained on the PDE residual alone - no reference temperatures",
            ha="center", fontsize=8.0, color=INK)

    # ---------------- right panel: the outcome ----------------------------
    ax.add_patch(Rectangle((150, 16), 66, 72, fc=PANEL, ec="#D5DBE2", lw=0.8))
    ax.text(183, 83, "accuracy and size transfer", ha="center", fontsize=9.4,
            color=INK)

    pax = fig.add_axes([0.715, 0.345, 0.225, 0.325])
    pax.set_facecolor("white")
    lam_tr = [29.6, 33.0, 46.0, 74.1, 39.5, 56.0, 80.6]
    err_tr = [0.24, 0.19, 0.19, 0.26, 0.15, 0.14, 0.19]
    lam_sp = [109.7, 157.9, 203.9]
    err_sp = [0.42, 0.75, 1.08]
    lam_cy = [102.4, 154.4]
    err_cy = [0.79, 2.2]
    pax.axvspan(min(lam_tr), max(lam_tr), color="#E8EEF4", zorder=0)
    pax.plot(lam_tr, err_tr, "o", color=B2, ms=4.0, mfc="white", mew=0.9,
             label="training family")
    pax.plot(lam_sp, err_sp, "s--", color=ORANGE, ms=4.0, lw=1.0, mfc="none",
             mew=0.9, label="spheres, beyond training")
    pax.plot(lam_cy, err_cy, "^--", color="#2CA02C", ms=4.4, lw=1.0,
             mfc="none", mew=0.9, label="cylinders, beyond training")
    pax.set_xscale("log")
    pax.set_yscale("log")
    pax.set_ylabel("relative $L_2$, %", fontsize=7.6, labelpad=2)
    pax.set_xticks([30, 100, 200])
    pax.set_xticklabels(["30", "100", "200"])
    pax.set_yticks([0.2, 0.5, 1.0, 2.0])
    pax.set_yticklabels(["0.2", "0.5", "1", "2"])
    pax.minorticks_off()
    pax.tick_params(labelsize=6.6, pad=1.5)
    pax.grid(which="both", lw=0.4, color="#DDDDDD")
    pax.set_axisbelow(True)
    pax.legend(fontsize=6.2, framealpha=1.0, edgecolor="#CCCCCC",
               loc="upper left")
    for s in pax.spines.values():
        s.set_linewidth(0.7)

    ax.text(183, 32.0, "first Dirichlet eigenvalue $\\lambda_1$",
            ha="center", fontsize=7.4, color=GREY)
    ax.text(183, 25.5, "0.19% mean over the seven domains", ha="center",
            fontsize=9.6, color=INK)
    ax.text(183, 20.0,
            "1.08% at 2.5x the largest $\\lambda_1$ seen in training",
            ha="center", fontsize=8.2, color=GREY)

    for x0, x1 in ((65.0, 69.0), (145.0, 149.0)):
        ax.add_patch(FancyArrowPatch((x0, 78), (x1, 78),
                                     arrowstyle="-|>", mutation_scale=11,
                                     lw=1.0, color=GREY))

    ax.text(110, 9,
            "Belkin, Alhaj Hasan, Koroleva - Scaling physics-informed neural "
            "networks for transient heat conduction",
            ha="center", fontsize=7.6, color=GREY)

    base = os.path.join(OUT, "graphical_abstract")
    kw = dict(bbox_inches="tight", pad_inches=0.03)
    fig.savefig(base + ".png", dpi=300, **kw)
    fig.savefig(base + ".pdf", **kw)
    im = Image.open(base + ".png").convert("RGB")
    im.save(base + ".tif", format="TIFF", compression="tiff_lzw",
            dpi=(300, 300))
    plt.close(fig)
    w, h = im.size
    ok = (w >= 1100 and h >= 560)
    print("graphical abstract: %dx%d px -> %s (MDPI minimum 1100 x 560)"
          % (w, h, "OK" if ok else "TOO SMALL"))
    print("written:", base + " .png/.pdf/.tif")


if __name__ == "__main__":
    main()
