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

"""Manuscript figures that need no trained weights. English, 600 dpi.

Writes figure01..figure26 as PNG, TIFF, PDF and EPS. The rest are built by
rebuild_figures_model_en.py and retitle_figures_en.py.

    python rebuild_figures_en.py [output_dir]
"""
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
OUT = (sys.argv[1] if len(sys.argv) > 1
       else os.environ.get("FIG_OUT",
                           os.path.join(HERE, "out")))
OUT = os.path.abspath(OUT)
os.makedirs(OUT, exist_ok=True)
DPI = int(os.environ.get("FIG_DPI", "600"))

# Digitized ablation series and the recorded run metrics.
DATA = os.environ.get("FIG_DATA", os.path.join(HERE, "data"))

SERIF = "Times New Roman"
plt.rcParams.update({
    "font.family": "serif", "font.serif": [SERIF, "DejaVu Serif"],
    "mathtext.fontset": "custom", "mathtext.rm": SERIF,
    "mathtext.it": "%s:italic" % SERIF, "mathtext.bf": "%s:bold" % SERIF,
    "axes.linewidth": 0.7, "font.size": 9,
    "axes.formatter.use_locale": False,      # decimal point, never a comma
    "axes.unicode_minus": False,             # hyphen-minus inside artwork
    "xtick.direction": "in", "ytick.direction": "in",
})

INK, GREY, ACC = "#000000", "#555555", "#1F4E79"
BLUE, RED = "#2C6FAD", "#C0392B"
B2, ORANGE, GREEN = "#1F77B4", "#E07B20", "#2CA02C"
STYLE = [(B2, "o", "-"), (ORANGE, "s", "--"), (GREEN, "^", "-.")]

BUILT = []


def save(fig, name, eps=True):
    """Write all four formats at >= DPI for the layout width.

    bbox_inches="tight" crops the margin, so figsize x dpi overstates the
    delivered resolution; the loop raises the render dpi until it clears.
    """
    base = os.path.join(OUT, name)
    kw = dict(bbox_inches="tight", pad_inches=0.02)
    w_in = fig.get_size_inches()[0]
    w_cm = w_in * 2.54

    render = DPI
    for _ in range(4):
        fig.savefig(base + ".png", dpi=render, **kw)
        px = Image.open(base + ".png").size[0]
        eff = px / w_in
        if eff >= DPI:
            break
        render = int(math.ceil(render * (DPI / eff) * 1.02))

    fig.savefig(base + ".pdf", **kw)
    if eps:
        try:
            fig.savefig(base + ".eps", format="eps", **kw)
        except Exception:
            pass
    im = Image.open(base + ".png").convert("RGB")
    im.save(base + ".tif", format="TIFF", compression="tiff_lzw",
            dpi=(DPI, DPI))
    eff = round(im.size[0] / w_in)
    print("  %-12s %5dx%-5d = %4d dpi at %.1f cm  (rendered at %d)" %
          (name, im.size[0], im.size[1], eff, w_cm, render))
    BUILT.append({"name": name, "px": list(im.size), "dpi": eff,
                  "width_cm": round(w_cm, 2)})
    plt.close(fig)


# ===================================================== Figure 1: 2D setup
def figure01():
    fig, ax = plt.subplots(figsize=(8.2 / 2.54, 7.4 / 2.54))
    n = 400
    x = np.linspace(0, 1, n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    U = np.sin(np.pi * X) * np.sin(np.pi * Y)
    cf = ax.contourf(X, Y, U, levels=40, cmap="inferno")
    ax.contour(X, Y, U, levels=8, colors="white", linewidths=0.35, alpha=0.55)
    for s in ax.spines.values():
        s.set_linewidth(1.6)
        s.set_color(INK)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_aspect("equal")
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("$u(x,y,0)$", fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5)
    cb.outline.set_linewidth(0.6)
    ax.set_title(r"$\Omega=[0,1]^2$,  $u|_{\partial\Omega}=0$,"
                 r"  $u(x,y,0)=\sin\pi x\,\sin\pi y$", fontsize=8.6, pad=7)
    save(fig, "figure01", eps=False)


# ============================================ Figures 2, 11: network schematics
def arch(name, inputs, outputs, nlayers, nneur, caption):
    fig, ax = plt.subplots(figsize=(15.0 / 2.54, 5.4 / 2.54))
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(9, 44)
    xs = np.linspace(10, 90, nlayers + 2)
    ymid = 26.0

    def column(x, labels, col, w=7.0, box=True):
        n = len(labels)
        h, gap = 3.6, 1.5
        top = ymid + (n * h + (n - 1) * gap) / 2
        cy = []
        for i, lb in enumerate(labels):
            y = top - i * (h + gap) - h / 2
            if box:
                ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h,
                                           fc="white", ec=col, lw=0.9,
                                           joinstyle="round"))
            ax.text(x, y, lb, ha="center", va="center", fontsize=8.2,
                    color=col)
            cy.append(y)
        return cy

    yin = column(xs[0], inputs, ACC)
    for x in xs[1:-1]:
        ax.add_patch(plt.Rectangle((x - 5.0, ymid - 9.5), 10.0, 19.0,
                                   fc="#F2F4F7", ec=GREY, lw=0.8))
        ax.text(x, ymid + 1.6, "%d" % nneur, ha="center", va="center",
                fontsize=9.0, color=INK)
        ax.text(x, ymid - 3.0, "neurons", ha="center", va="center",
                fontsize=7.2, color=GREY)
    yout = column(xs[-1], outputs, "#B4531F")

    for y in yin:
        ax.annotate("", xy=(xs[1] - 5.2, ymid), xytext=(xs[0] + 3.6, y),
                    arrowprops=dict(arrowstyle="->", lw=0.5, color="#9AA5B1"))
    for k in range(len(xs) - 3):
        ax.annotate("", xy=(xs[k + 2] - 5.2, ymid),
                    xytext=(xs[k + 1] + 5.2, ymid),
                    arrowprops=dict(arrowstyle="->", lw=0.8, color=GREY))
    for y in yout:
        ax.annotate("", xy=(xs[-1] - 3.6, y), xytext=(xs[-2] + 5.2, ymid),
                    arrowprops=dict(arrowstyle="->", lw=0.5, color="#9AA5B1"))

    ax.text(xs[0], ymid + 14.5, "input", ha="center", fontsize=8.4, color=ACC)
    ax.text((xs[1] + xs[-2]) / 2, ymid + 14.5, "%d hidden layers" % nlayers,
            ha="center", fontsize=8.4, color=INK)
    ax.text(xs[-1], ymid + 14.5, "output", ha="center", fontsize=8.4,
            color="#B4531F")
    ax.text(50, 12.0, caption, ha="center", va="center", fontsize=8.0,
            color=GREY)
    save(fig, name)


# ====================================== Figure 3: residual evaluation cost
def figure03():
    N, d = 8000, 3
    dims = [(4, 128)] + [(128, 128)] * 4 + [(128, 4)]
    per_pt = sum(2 * a * b for a, b in dims)
    Ff = per_pt * N
    fpe_ad = 1 + 2 + 4 * d
    fpe_fd = 2 * (d + 1) + 1
    g_ad, g_fd = Ff * fpe_ad / 1e9, Ff * fpe_fd / 1e9

    fig, ax = plt.subplots(figsize=(9.0 / 2.54, 6.6 / 2.54))
    bars = ax.bar([0, 1], [g_ad, g_fd], width=0.52,
                  color=["#B9C6D4", "#9CC3A6"], edgecolor=INK, linewidth=0.8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["second-order\nautodifferentiation",
                        "mixed formulation,\nfinite differences"],
                       fontsize=8.2)
    ax.set_ylabel("GFLOP per residual evaluation", fontsize=8.4)
    for b, v, e in zip(bars, (g_ad, g_fd), (fpe_ad, fpe_fd)):
        ax.text(b.get_x() + b.get_width() / 2, v,
                "%.2f\n(%d equivalent passes)" % (v, e),
                ha="center", va="bottom", fontsize=8.0)
    ax.set_ylim(0, max(g_ad, g_fd) * 1.32)
    ax.set_title("$N = %s$ collocation points, $d = %d$" % ("8,000", d),
                 fontsize=8.6, pad=6)
    ax.grid(axis="y", lw=0.4, color="#DDDDDD")
    ax.set_axisbelow(True)
    save(fig, "figure03")
    print("     autodiff %d passes = %.2f GFLOP | FD %d passes = %.2f GFLOP "
          "| speed-up %.2fx" % (fpe_ad, g_ad, fpe_fd, g_fd, g_ad / g_fd))


# ================================ Figures 4-7, 9, 22: digitized ablation curves
LABELS = {
    "полный домен": "whole domain at once",
    "обучение по временным окнам": "expanding time windows",
    "абсолютные опорные точки": "absolute reference weighting",
    "относительные опорные точки": "relative reference weighting",
    "равные веса": "equal weights",
    "балансировка": "balanced weights",
    "обычный tanh-MLP": "fixed tanh MLP",
    "sin + адаптивная смесь": "sine + adaptive mixture",
    "мягкие": "soft",
    "жёсткий": "hard",
    "комплементарный": "complementary",
    "PINN и МКР": "PINN vs finite differences",
    "PINN и аналитический ряд": "PINN vs analytical series",
}
YL = "relative $L_2$ error, %"


def _series(D, key, order=None):
    ser = D[key]
    names = order or list(ser)
    return [(LABELS.get(nm, nm), sorted(ser[nm])) for nm in names]


def lineplot(D, name, key, title, order=None, figsize=(13.0, 6.6)):
    fig, ax = plt.subplots(figsize=(figsize[0] / 2.54, figsize[1] / 2.54))
    for k, (lab, pts) in enumerate(_series(D, key, order)):
        c, m, ls = STYLE[k % 3]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=c,
                marker=m, ms=3.4, lw=1.0, mew=0.6, mfc="white", label=lab)
    ax.set_xlabel("$t$")
    ax.set_ylabel(YL, fontsize=8.6)
    ax.set_title(title, fontsize=8.8, pad=6)
    ax.grid(lw=0.4, color="#DDDDDD")
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.0, framealpha=1.0, edgecolor="#BBBBBB")
    ax.tick_params(labelsize=8)
    save(fig, name)


def figure23(D):
    """Cylinder and sphere error curves as panels (a) and (b) of one file."""
    fig, axes = plt.subplots(1, 2, figsize=(16.0 / 2.54, 6.6 / 2.54))
    for ax, key, sub in ((axes[0], "fig19", "(a) cylinder"),
                         (axes[1], "fig19_b", "(b) sphere")):
        for k, (lab, pts) in enumerate(_series(D, key)):
            c, m, ls = STYLE[k % 3]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=c,
                    marker=m, ms=3.4, lw=1.0, mew=0.6, mfc="white", label=lab)
        ax.set_xlabel("$t$")
        ax.set_title(sub, fontsize=8.8, pad=6)
        ax.grid(lw=0.4, color="#DDDDDD")
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7.6, framealpha=1.0, edgecolor="#BBBBBB")
    axes[0].set_ylabel(YL, fontsize=8.6)
    fig.tight_layout()
    save(fig, "figure23")


# ================================================ Figure 8: optimizer refinement
def figure08():
    v = [5.62, 1.56]
    fig, ax = plt.subplots(figsize=(9.0 / 2.54, 6.6 / 2.54))
    b = ax.bar([0, 1], v, width=0.5, color=["#C9D6E2", "#BFDCC8"],
               edgecolor=INK, linewidth=0.8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Adam only", "Adam then L-BFGS"], fontsize=8.6)
    ax.set_ylabel("final relative $L_2$ error, %", fontsize=8.6)
    for bb, vv in zip(b, v):
        ax.text(bb.get_x() + bb.get_width() / 2, vv, "%.2f%%" % vv,
                ha="center", va="bottom", fontsize=8.4)
    ax.set_ylim(0, max(v) * 1.25)
    ax.grid(axis="y", lw=0.4, color="#DDDDDD")
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8)
    save(fig, "figure08")


# ============================== Figures 12, 13: collocation point clouds
def cloud(ax, Pin, Pb, title, legend=True):
    ax.scatter(Pin[:, 0], Pin[:, 1], Pin[:, 2], s=1.1, c=BLUE, alpha=0.50,
               marker="o", linewidths=0, depthshade=False, label="interior")
    ax.scatter(Pb[:, 0], Pb[:, 1], Pb[:, 2], s=2.2, c=RED, alpha=0.80,
               marker="x", linewidths=0.26, depthshade=False, label="boundary")
    ax.set_xlabel("$x$", labelpad=-8, fontsize=8)
    ax.set_ylabel("$y$", labelpad=-8, fontsize=8)
    ax.set_zlabel("$z$", labelpad=-8, fontsize=8)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_zticks([0, 1])
    ax.tick_params(labelsize=7, pad=-3)
    ax.set_title(title, fontsize=8.6, pad=-2)
    ax.view_init(elev=18, azim=-58)
    if legend:
        lg = ax.legend(loc="upper left", fontsize=7, frameon=True,
                       framealpha=1.0, edgecolor="#BBBBBB",
                       handletextpad=0.3, borderpad=0.35,
                       bbox_to_anchor=(-0.02, 1.02))
        for h in lg.legend_handles:
            h.set_sizes([9])
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass


def sample_cube(n, rng):
    return rng.random((n, 3))


def bdry_cube(n, rng):
    P = rng.random((n, 3))
    ax_ = rng.integers(0, 3, n)
    sd = rng.integers(0, 2, n)
    P[np.arange(n), ax_] = sd.astype(float)
    return P


def sample_cyl(n, rng, R=0.5):
    out = []
    while sum(len(o) for o in out) < n:
        P = rng.random((3 * n, 3))
        r2 = (P[:, 0] - 0.5) ** 2 + (P[:, 1] - 0.5) ** 2
        out.append(P[r2 < R * R])
    return np.concatenate(out)[:n]


def bdry_cyl(n, rng, R=0.5):
    nb = n // 2
    th = rng.random(nb) * 2 * np.pi
    side = np.column_stack([0.5 + R * np.cos(th), 0.5 + R * np.sin(th),
                            rng.random(nb)])
    m = n - nb
    rr = R * np.sqrt(rng.random(m))
    th2 = rng.random(m) * 2 * np.pi
    cap = np.column_stack([0.5 + rr * np.cos(th2), 0.5 + rr * np.sin(th2),
                           rng.integers(0, 2, m).astype(float)])
    return np.vstack([side, cap])


def sample_sph(n, rng, R=0.5):
    out = []
    while sum(len(o) for o in out) < n:
        P = rng.random((3 * n, 3))
        out.append(P[((P - 0.5) ** 2).sum(1) < R * R])
    return np.concatenate(out)[:n]


def bdry_sph(n, rng, R=0.5):
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return 0.5 + R * d


def figures_clouds():
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(8.0 / 2.54, 7.6 / 2.54))
    ax = fig.add_subplot(111, projection="3d")
    cloud(ax, sample_cube(2500, rng), bdry_cube(1500, rng), "cube")
    save(fig, "figure12", eps=False)

    fig = plt.figure(figsize=(15.0 / 2.54, 7.6 / 2.54))
    a1 = fig.add_subplot(121, projection="3d")
    cloud(a1, sample_cyl(2500, rng), bdry_cyl(1500, rng),
          "(a) cylinder, $R = 0.5$, $H = 1$")
    a2 = fig.add_subplot(122, projection="3d")
    cloud(a2, sample_sph(2500, rng), bdry_sph(1500, rng),
          "(b) sphere, $R = 0.5$")
    fig.subplots_adjust(wspace=0.02)
    save(fig, "figure13", eps=False)


# ================================== Figure 10: three-dimensional problem setup
def figure10():
    """Unit cube, the slice z = 0.5 and the initial distribution on it."""
    fig = plt.figure(figsize=(15.5 / 2.54, 6.6 / 2.54))
    ax = fig.add_subplot(121, projection="3d")
    r = [0, 1]
    for s, e in [((0, 0, 0), (1, 0, 0)), ((0, 0, 0), (0, 1, 0)),
                 ((0, 0, 0), (0, 0, 1)), ((1, 1, 1), (0, 1, 1)),
                 ((1, 1, 1), (1, 0, 1)), ((1, 1, 1), (1, 1, 0)),
                 ((1, 0, 0), (1, 1, 0)), ((1, 0, 0), (1, 0, 1)),
                 ((0, 1, 0), (1, 1, 0)), ((0, 1, 0), (0, 1, 1)),
                 ((0, 0, 1), (1, 0, 1)), ((0, 0, 1), (0, 1, 1))]:
        ax.plot(*zip(s, e), color=INK, lw=0.9)
    gg = np.linspace(0, 1, 60)
    XX, YY = np.meshgrid(gg, gg)
    ax.plot_surface(XX, YY, np.full_like(XX, 0.5), color=BLUE, alpha=0.22,
                    linewidth=0, antialiased=True)
    ax.set_xlabel("$x$", labelpad=-8, fontsize=8)
    ax.set_ylabel("$y$", labelpad=-8, fontsize=8)
    ax.set_zlabel("$z$", labelpad=-8, fontsize=8)
    ax.set_xticks(r)
    ax.set_yticks(r)
    ax.set_zticks([0, 0.5, 1])
    ax.tick_params(labelsize=7, pad=-3)
    ax.view_init(elev=18, azim=-58)
    ax.set_title("(a) unit cube, $u|_{\\partial\\Omega} = 0$,\nslice $z = 0.5$",
                 fontsize=8.4, pad=-2)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass

    ax2 = fig.add_subplot(122)
    n = 320
    x = np.linspace(0, 1, n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    U = np.sin(np.pi * X) * np.sin(np.pi * Y) * math.sin(np.pi * 0.5)
    cf = ax2.contourf(X, Y, U, levels=40, cmap="inferno")
    ax2.set_xlabel("$x$")
    ax2.set_ylabel("$y$")
    ax2.set_xticks([0, 0.5, 1])
    ax2.set_yticks([0, 0.5, 1])
    ax2.set_aspect("equal")
    ax2.set_title("(b) $u(x,y,0.5,0) = \\sin\\pi x\\,\\sin\\pi y$",
                  fontsize=8.4, pad=5)
    cb = fig.colorbar(cf, ax=ax2, fraction=0.046, pad=0.03)
    cb.set_label("$u$", fontsize=8.4)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_linewidth(0.6)
    save(fig, "figure10", eps=False)


# ========== Figure 14: structure of the spectrally normalized representation
def figure14():
    fig = plt.figure(figsize=(16.0 / 2.54, 7.4 / 2.54))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.axis("off")
    YEQ, YBR, YROLE, YSRC = 41.5, 35.8, 32.8, 26.2
    ax.text(1.0, YEQ, r"$u(\mathbf{x},t)\;=$", fontsize=11, va="center",
            ha="left", color=INK)

    FAC = [
        (25.0, 7.0, r"$\dfrac{q}{a\lambda_1}$",
         "amplitude\nscale", "spectrum"),
        (46.0, 9.5, r"$1-e^{-a\lambda_1 t}$",
         "heating\nrate", "spectrum"),
        (64.0, 4.5, r"$w(\mathbf{x})$",
         "boundary\ncondition", "geometry"),
        (86.0, 13.0, r"$M(\mathbf{x},t,w,\nabla w,\ldots)$",
         "dimensionless\nprofile", "network"),
    ]
    DOTS = [34.2, 57.5, 70.8]

    def bracket(x1, x2, y, col):
        ax.plot([x1, x1, x2, x2], [y + 1.0, y, y, y + 1.0], lw=0.7, color=col,
                solid_joinstyle="miter", clip_on=False)
        xc = 0.5 * (x1 + x2)
        ax.plot([xc, xc], [y, y - 1.3], lw=0.7, color=col, clip_on=False)

    for (xc, half, expr, role, src) in FAC:
        col = ACC if src == "network" else INK
        ax.text(xc, YEQ, expr, fontsize=11, va="center", ha="center",
                color=col)
        bracket(xc - half, xc + half, YBR, GREY)
        ax.text(xc, YROLE, role, fontsize=8.5, ha="center", va="top",
                color=col, linespacing=1.4)
        ax.text(xc, YSRC, src, fontsize=7.5, ha="center", va="top",
                color=GREY, style="italic")
    for xd in DOTS:
        ax.text(xd, YEQ, r"$\cdot$", fontsize=11, va="center", ha="center",
                color=GREY)
    ax.plot([1.0, 99.0], [21.4, 21.4], lw=0.6, color="#BBBBBB", clip_on=False)

    NOTES = [
        r"$\lambda_1$ is the first eigenvalue of the Dirichlet problem "
        r"$-\Delta\varphi_1=\lambda_1\varphi_1$ in $\Omega$, $\varphi_1=0$ on "
        r"$\partial\Omega$: cube $3\pi^2$, sphere $(\pi/R)^2$, cylinder "
        r"$(j_{01}/R)^2+(\pi/H)^2$;",
        r"for a domain of arbitrary shape $\lambda_1$ is computed numerically "
        r"once, before training; it is not fed to the network and enters only "
        r"the analytical factors.",
        r"$w=0$ on $\partial\Omega$ and $1-e^{-a\lambda_1t}=0$ at $t=0$, so "
        r"the boundary and initial conditions hold exactly and are absent from "
        r"the loss function.",
        r"Network input: $\mathbf{x}$, $t$, $w$, "
        r"$\nabla w/\sqrt{\lambda_1}$ and global shape descriptors; output: "
        r"$M$, $p_x$, $p_y$, $p_z$.",
    ]
    y = 17.6
    for ln in NOTES:
        ax.text(1.0, y, ln, fontsize=7.8, ha="left", va="top", color=INK)
        y -= 4.4
    save(fig, "figure14")


# ================= Figure 17: two-dimensional finite-element reference field
def figure18():
    """Reference 2D field from the finite-element export (983 nodes, 21 instants).

    Interpolated to a uniform grid for display only. Falls back to the
    analytical series if the export is missing.
    """
    src = os.path.join(DATA, "fem_reference_2d.txt")
    if not os.path.exists(src):
        print("  !! %s missing - drawing the analytical series instead" % src)
        return _figure17_analytic()
    from scipy.interpolate import griddata
    d = np.loadtxt(src, comments="%")
    X, Y, U = d[:, 0], d[:, 1], d[:, 2:]
    times = np.round(np.arange(0, 1.0001, 0.05), 3)
    show = (0.0, 0.25, 0.5, 1.0)
    idx = [int(np.argmin(np.abs(times - t))) for t in show]
    g = np.linspace(0, 1, 400)
    GX, GY = np.meshgrid(g, g, indexing="ij")
    vmax = float(U[:, idx[0]].max())
    fig, axes = plt.subplots(1, 4, figsize=(15.5 / 2.54, 4.6 / 2.54))
    for ax, t, k in zip(axes, show, idx):
        Z = griddata((X, Y), U[:, k], (GX, GY), method="cubic")
        Z = np.where(np.isnan(Z),
                     griddata((X, Y), U[:, k], (GX, GY), method="nearest"), Z)
        im = ax.imshow(Z.T, origin="lower", extent=[0, 1, 0, 1],
                       cmap="viridis", vmin=0, vmax=vmax)
        ax.set_title("$t = %.2f$" % t, fontsize=8.4, pad=3)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.tick_params(labelsize=7)
    cb = fig.colorbar(im, ax=axes, fraction=0.026, pad=0.02)
    cb.set_label("$u$", fontsize=8.4)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_linewidth(0.6)
    print("     reference nodes: %d, instants: %d" % (len(X), U.shape[1]))
    save(fig, "figure18", eps=False)


def _figure17_analytic():
    a, q = 0.5, 1.0
    N = 61
    odd = np.arange(1, N + 1, 2)
    M_, Nn = np.meshgrid(odd, odd, indexing="ij")
    lam = np.pi ** 2 * (M_ ** 2 + Nn ** 2)
    c = 16.0 / (np.pi ** 2 * M_ * Nn)
    g = np.linspace(0, 1, 320)
    X, Y = np.meshgrid(g, g, indexing="ij")
    SX = np.sin(np.pi * X[..., None, None] * M_)
    SY = np.sin(np.pi * Y[..., None, None] * Nn)
    base = SX * SY * (q * c / (a * lam))
    times = (0.0, 0.25, 0.5, 1.0)
    fig, axes = plt.subplots(1, 4, figsize=(15.5 / 2.54, 4.6 / 2.54))
    for ax, t in zip(axes, times):
        u = (base * (1 - np.exp(-a * lam * t))).sum((2, 3))
        u = u + np.sin(np.pi * X) * np.sin(np.pi * Y) * \
            math.exp(-a * 2 * np.pi ** 2 * t)
        im = ax.imshow(u.T, origin="lower", extent=[0, 1, 0, 1],
                       cmap="viridis", vmin=0, vmax=1.0)
        ax.set_title("$t = %.2f$" % t, fontsize=8.4, pad=3)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.tick_params(labelsize=7)
    cb = fig.colorbar(im, ax=axes, fraction=0.026, pad=0.02)
    cb.set_label("$u$", fontsize=8.4)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_linewidth(0.6)
    save(fig, "figure18", eps=False)


# ==================== Figure 19: cube error against time, both references
def figure20(D):
    """Cube error vs time: PINN against each of the two references."""
    # The PINN-vs-analytical curve is taken from the recorded run metrics,
    # which are the numbers quoted in the text (0.25-0.42%). Only the
    # PINN-vs-finite-differences curve has to come from the digitized record,
    # since it was not stored separately.
    fdm = _series(D, "fig16", order=["PINN и МКР"])[0][1]
    per = json.load(open(os.path.join(PKG, "results", "metrics_final.json"),
                         encoding="utf-8"))["per_time"]
    an = [(t, e * 100) for t, e in per if t > 0]

    fig, ax = plt.subplots(figsize=(13.0 / 2.54, 6.6 / 2.54))
    ax.plot([p[0] for p in fdm], [p[1] for p in fdm], "--", color=B2,
            marker="s", ms=3.4, lw=1.0, mew=0.9, mfc="white",
            label="PINN vs finite differences")
    ax.plot([p[0] for p in an], [p[1] for p in an], "-", color=ORANGE,
            marker="o", ms=3.4, lw=1.0, mew=0.9, mfc="white",
            label="PINN vs analytical series")
    lo = min(p[1] for p in an)
    hi = max(p[1] for p in an)
    ax.set_xlabel("$t$")
    ax.set_ylabel(YL, fontsize=8.6)
    ax.set_title("Cube: PINN against the finite-difference calculation and "
                 "the analytical series", fontsize=8.8, pad=6)
    ax.grid(lw=0.4, color="#DDDDDD")
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.0, framealpha=1.0, edgecolor="#BBBBBB")
    ax.tick_params(labelsize=8)
    save(fig, "figure20")
    print("     error range over the interval: %.2f-%.2f%% "
          "(manuscript states 0.25-0.42%%)" % (lo, hi))


# ========================= Figure 24: size transfer against the eigenvalue
def figure25():
    """Error vs first eigenvalue: Table 7 plus the size-transfer tests."""
    J01 = 2.404825558

    def lam_sph(R):
        return (np.pi / R) ** 2

    def lam_cyl(R, H=1.0):
        return (J01 / R) ** 2 + (np.pi / H) ** 2

    train = [("cube", 3 * np.pi ** 2, 0.24),
             ("cylinder $R = 0.5$", lam_cyl(0.5), 0.19),
             ("cylinder $R = 0.4$", lam_cyl(0.4), 0.19),
             ("cylinder $R = 0.3$", lam_cyl(0.3), 0.26),
             ("sphere $R = 0.5$", lam_sph(0.5), 0.15),
             ("sphere $R = 0.42$", lam_sph(0.42), 0.14),
             ("sphere $R = 0.35$", lam_sph(0.35), 0.19)]
    test_sph = [(lam_sph(0.30), 0.42), (lam_sph(0.25), 0.75),
                (lam_sph(0.22), 1.08)]
    test_cyl = [(lam_cyl(0.25), 0.79), (lam_cyl(0.20), 2.2)]

    lo = min(l for _, l, _ in train)
    hi = max(l for _, l, _ in train)

    fig, ax = plt.subplots(figsize=(13.5 / 2.54, 7.0 / 2.54))
    ax.axvspan(lo, hi, color="#E8EEF4", zorder=0)
    ax.text((lo * hi) ** 0.5, 2.9, "training range of $\\lambda_1$",
            ha="center", fontsize=7.8, color=GREY)
    ax.plot([l for _, l, _ in train], [e for _, _, e in train], "o",
            color=B2, ms=4.2, mfc="white", mew=0.9, label="training family")
    ax.plot([l for l, _ in test_sph], [e for _, e in test_sph], "s--",
            color=ORANGE, ms=4.2, lw=1.0, mfc="white", mew=0.9,
            label="spheres outside the training range")
    ax.plot([l for l, _ in test_cyl], [e for _, e in test_cyl], "^--",
            color=GREEN, ms=4.6, lw=1.0, mfc="white", mew=0.9,
            label="cylinders outside the training range")
    for l, e in test_sph:
        ax.annotate("%.2f%%" % e, (l, e), textcoords="offset points",
                    xytext=(0, 6), ha="center", fontsize=7.4, color=ORANGE)
    for l, e in test_cyl:
        ax.annotate("%.2f%%" % e, (l, e), textcoords="offset points",
                    xytext=(0, 6), ha="center", fontsize=7.4, color=GREEN)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("first Dirichlet eigenvalue $\\lambda_1$", fontsize=8.6)
    ax.set_ylabel(YL, fontsize=8.6)
    ax.grid(which="both", lw=0.4, color="#DDDDDD")
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.8, framealpha=1.0, edgecolor="#BBBBBB", loc="upper left")
    ax.tick_params(labelsize=8)
    save(fig, "figure25")


# ================== Figure 25: maximum temperature during heating
LAM1 = {"cube": 29.61, "cyl5010": 33.00, "sph50": 39.48}
EN = {"cube": "cube", "cyl5010": "cylinder $R = 0.5$, $H = 1$",
      "sph50": "sphere $R = 0.5$"}


def figure26():
    """Peak temperature vs time, from results/e5_heating.json.

    Marker on each curve is the recorded t95.
    """
    path = os.path.join(PKG, "results", "e5_heating.json")
    rec = json.load(open(path, encoding="utf-8"))
    nd, times = rec["nondim"], rec["times"]

    fig, ax = plt.subplots(figsize=(13.0 / 2.54, 6.8 / 2.54))
    for k, key in enumerate(rec["heat_keys"]):
        e = nd[key]
        c, m, ls = STYLE[k % 3]
        lab = "%s, $\\lambda_1 = %.1f$" % (EN.get(key, key), LAM1.get(key, 0))
        ax.plot(times, e["peak_pinn"], ls, color=c, lw=1.2, label=lab)
        ax.plot(times[::3], e["peak_ref"][::3], "o", color=c, ms=3.0,
                mfc="none", mew=0.7)
        t95, uss = e["t95"], e["u_max_ss"]
        ax.plot([t95], [0.95 * uss], m, color=c, ms=4.6, mfc="white", mew=1.0)
        ax.annotate("$t_{95} = %.3f$" % t95, (t95, 0.95 * uss),
                    textcoords="offset points", xytext=(7, -9),
                    fontsize=7.4, color=c)
        print("     %-9s u_max,ss = %.3f  t63 = %.3f  t95 = %.3f"
              % (key, uss, e["t63"], t95))
    ax.plot([], [], "o", color=GREY, ms=3.0, mfc="none", mew=0.7,
            label="reference solution")
    ax.set_xlabel("$t$")
    ax.set_ylabel("maximum temperature $u_{\\max}$", fontsize=8.6)
    ax.set_xlim(0, max(times))
    ax.grid(lw=0.4, color="#DDDDDD")
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.8, framealpha=1.0, edgecolor="#BBBBBB",
              loc="lower right")
    ax.tick_params(labelsize=8)
    save(fig, "figure26")


def figure16():
    """Normalized mean temperature vs tau = a*lambda1*t.

    The point of the figure is that the curves collapse onto one another.
    """
    path = os.path.join(PKG, "results", "e5_heating.json")
    rec = json.load(open(path, encoding="utf-8"))
    nd = rec["nondim"]
    times = np.asarray(rec["times"], dtype=float)
    a = 0.5

    fig, ax = plt.subplots(figsize=(13.0 / 2.54, 6.8 / 2.54))
    for k, key in enumerate(rec["heat_keys"]):
        e = nd[key]
        c, m, ls = STYLE[k % 3]
        lam = LAM1.get(key)
        tau = a * lam * times
        y = np.asarray(e["mean_pinn"], dtype=float) / e["u_mean_ss"]
        ax.plot(tau, y, ls, color=c, lw=1.2,
                label="%s, $\\lambda_1 = %.1f$" % (EN.get(key, key), lam))
    tau = np.linspace(0, 6, 300)
    ax.plot(tau, 1 - np.exp(-tau), ":", color=INK, lw=1.0,
            label="single-mode law $1-e^{-\\tau}$")
    ax.set_xlabel("dimensionless time $\\tau = a\\lambda_1 t$", fontsize=8.6)
    ax.set_ylabel("$\\bar{u}(t)\\,/\\,\\bar{u}_{ss}$", fontsize=8.6)
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 1.05)
    ax.grid(lw=0.4, color="#DDDDDD")
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.8, framealpha=1.0, edgecolor="#BBBBBB",
              loc="lower right")
    ax.tick_params(labelsize=8)
    save(fig, "figure16")


def main():
    print("Rebuilding the model-independent figures in English at %d dpi" % DPI)
    print("output:", OUT)
    figure01()
    arch("figure02", ["$x$", "$y$", "$t$"], ["$u$"], 6, 128,
         "six hidden layers of 128 neurons; sine in the first layer, "
         "GELU afterwards; 83,201 trainable parameters")
    figure03()
    dfile = os.path.join(DATA, "digitized.json")
    if os.path.exists(dfile):
        D = json.load(open(dfile, encoding="utf-8"))
        lineplot(D, "figure04", "fig06",
                 "Temporal causality: training over expanding windows",
                 order=["полный домен", "обучение по временным окнам"])
        lineplot(D, "figure05", "fig07",
                 "Relative weighting of the reference points",
                 order=["абсолютные опорные точки",
                        "относительные опорные точки"])
        lineplot(D, "figure06", "fig08",
                 "Imbalance of the loss-function terms",
                 order=["равные веса", "балансировка"])
        lineplot(D, "figure07", "fig09", "Form of the nonlinearity",
                 order=["обычный tanh-MLP", "sin + адаптивная смесь"])
        lineplot(D, "figure09", "fig11",
                 "Enforcement of the initial and boundary conditions",
                 order=["мягкие", "жёсткий", "комплементарный"])
        figure23(D)
        figure20(D)
    else:
        print("  !! %s not found - figures 4-7, 9 and 22 skipped" % dfile)
    figure08()
    figure10()
    arch("figure11", ["$x$", "$y$", "$z$", "$t$"],
         ["$u$", "$p_x$", "$p_y$", "$p_z$"], 5, 256,
         "mixed formulation: five hidden layers of 256 neurons; outputs are "
         "the temperature and the three gradient components")
    figures_clouds()
    figure14()
    figure18()
    figure16()
    figure25()
    figure26()

    # A manifest so the manuscript is laid out at each figure's design width;
    # that width is what the 600 dpi guarantee above is stated against.
    man = os.path.join(OUT, "figure_manifest.json")
    old = {}
    if os.path.exists(man):
        try:
            old = {e["name"]: e for e in json.load(open(man, encoding="utf-8"))}
        except Exception:
            old = {}
    for e in BUILT:
        old[e["name"]] = e
    entries = sorted(old.values(), key=lambda e: e["name"])
    json.dump(entries, open(man, "w", encoding="utf-8"), indent=1)

    bad = [e for e in BUILT if e["dpi"] < 600]
    print("\n%d figures written to %s" % (len(BUILT), OUT))
    print("manifest:", man, "(%d entries)" % len(entries))
    if bad:
        print("BELOW 600 dpi:", [e["name"] for e in bad])
    else:
        print("every figure clears 600 dpi at its layout width")


if __name__ == "__main__":
    main()
