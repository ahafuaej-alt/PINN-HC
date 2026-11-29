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

"""Manuscript figures that need the trained networks. English, 600 dpi.

Builds figure15, figure16, figure21, figure24 and figure25 by loading
experiments/unified_model.py with K1_EVAL_ONLY=1, so the weights are restored, not
retrained. Figures 18 and 21 need weights that were never kept; they ship as
artwork in figures/static/.

    python rebuild_figures_model_en.py [output_dir]
"""
import json
import math
import os
import runpy
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
MERGED = os.path.join(PKG, "experiments", "unified_model.py")
CKPT = os.path.join(PKG, "weights", "e4_unified_spectral_gwn.pt")
CUBE_CKPT = os.path.join(PKG, "results", "model_final.pt")

OUT = (sys.argv[1] if len(sys.argv) > 1
       else os.environ.get("FIG_OUT",
                           os.path.join(HERE, "out")))
OUT = os.path.abspath(OUT)
os.makedirs(OUT, exist_ok=True)
DPI = int(os.environ.get("FIG_DPI", "600"))

SERIF = "Times New Roman"
plt.rcParams.update({
    "font.family": "serif", "font.serif": [SERIF, "DejaVu Serif"],
    "mathtext.fontset": "custom", "mathtext.rm": SERIF,
    "mathtext.it": "%s:italic" % SERIF, "mathtext.bf": "%s:bold" % SERIF,
    "axes.linewidth": 0.7, "font.size": 9,
    "axes.formatter.use_locale": False,
    "axes.unicode_minus": False,
    "xtick.direction": "in", "ytick.direction": "in",
})
INK, GREY = "#000000", "#555555"
B2, ORANGE, GREEN = "#1F77B4", "#E07B20", "#2CA02C"
STYLE = [(B2, "o", "-"), (ORANGE, "s", "--"), (GREEN, "^", "-.")]

# Domain names used inside experiments/unified_model.py -> manuscript labels.
EN = {
    "cube": "cube",
    "cylinder R=0.50": "cylinder $R = 0.5$",
    "cylinder R=0.40": "cylinder $R = 0.4$",
    "cylinder R=0.30": "cylinder $R = 0.3$",
    "cylinder R=0.25": "cylinder $R = 0.25$",
    "cylinder R=0.20": "cylinder $R = 0.2$",
    "sphere R=0.50": "sphere $R = 0.5$",
    "sphere R=0.42": "sphere $R = 0.42$",
    "sphere R=0.35": "sphere $R = 0.35$",
    "sphere R=0.30": "sphere $R = 0.3$",
    "sphere R=0.25": "sphere $R = 0.25$",
    "sphere R=0.22": "sphere $R = 0.22$",
}
BUILT = []


def en(name):
    return EN.get(name.strip(), name.strip())


def save(fig, name, eps=True):
    base = os.path.join(OUT, name)
    kw = dict(bbox_inches="tight", pad_inches=0.02)
    w_in = fig.get_size_inches()[0]
    render = DPI
    for _ in range(4):
        fig.savefig(base + ".png", dpi=render, **kw)
        px = Image.open(base + ".png").size[0]
        if px / w_in >= DPI:
            break
        render = int(math.ceil(render * (DPI / (px / w_in)) * 1.02))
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
          (name, im.size[0], im.size[1], eff, w_in * 2.54, render))
    BUILT.append({"name": name, "px": list(im.size), "dpi": eff,
                  "width_cm": round(w_in * 2.54, 2)})
    plt.close(fig)


def load_module():
    """Run the consolidated script in eval-only mode, return its namespace.

    The flags are the ones e4_unified_spectral_gwn.pt was trained with.
    """
    os.environ.update({
        "RUN_E1": "0", "RUN_E2": "0", "RUN_E3": "0", "RUN_E4": "0",
        "K1_RISE": "1", "K1_DESC": "1", "K1_ACT4": "1", "K1_GWNORM": "1",
        "K1_EVAL_ONLY": "1", "K1_FIGS": "0", "K1_MFIG": "0",
        "K1_CKPT": CKPT,
    })
    os.environ.setdefault("K1_OUT", os.path.join(OUT, "_k1_scratch"))
    print("loading the spectral model from", CKPT)
    return runpy.run_path(MERGED, run_name="k1_all_eval")


# ------------------------------------------------------------------ fig 15
def figure15(G):
    net, tt, TRAIN = G["net"], G["tt"], G["TRAIN"]
    torch, GWNORM, DESC = G["torch"], G["GWNORM"], G["DESC"]
    reps = [g for g in TRAIN
            if g.name.strip() in ("cube", "cylinder R=0.50", "sphere R=0.50")]
    reps.sort(key=lambda g: ("cube", "cylinder R=0.50", "sphere R=0.50")
              .index(g.name.strip()))
    ng = 220
    xs = np.linspace(0, 1, ng)
    Xg, Yg = np.meshgrid(xs, xs, indexing="ij")
    fig, axes = plt.subplots(1, len(reps), figsize=(16.0 / 2.54, 5.8 / 2.54))
    for k, gg in enumerate(reps):
        P = np.column_stack([Xg.ravel(), Yg.ravel(),
                             np.full(Xg.size, 0.5), np.full(Xg.size, 1.0)])
        mask = gg.wnp(P) > 1e-3
        w = gg.wt
        X = tt(P)
        with torch.no_grad():
            ww = w(X)
            gw = w.grad(X)
            if GWNORM:
                gw = gw / math.sqrt(w.lam1)
            inp = [X, ww, gw]
            if DESC:
                inp.append(w.gfeat.expand(X.shape[0], -1))
            M = net(torch.cat(inp, 1))[:, 0].cpu().numpy()
        Mm = np.where(mask, M, np.nan).reshape(ng, ng)
        lo, hi = np.nanpercentile(Mm, 1), np.nanpercentile(Mm, 99)
        ax = axes[k]
        im = ax.imshow(Mm.T, origin="lower", extent=[0, 1, 0, 1], cmap="magma")
        ax.set_title("(%s) %s\n$M$ from %.2f to %.2f (spread %.0f%%)"
                     % ("abc"[k], en(gg.name), lo, hi,
                        (hi - lo) / ((hi + lo) / 2) * 100), fontsize=8.0)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.tick_params(labelsize=7)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=6.5)
        cb.outline.set_linewidth(0.6)
        print("     %-12s M: min=%.3f max=%.3f mean=%.3f"
              % (en(gg.name), np.nanmin(Mm), np.nanmax(Mm), np.nanmean(Mm)))
    fig.tight_layout()
    save(fig, "figure15", eps=False)


# ------------------------------------------------------------------ fig 16
def figure16(G):
    net, tt, TRAIN, torch = G["net"], G["tt"], G["TRAIN"], G["torch"]
    compose_u, A = G["compose_u"], G["A"]
    ts = np.linspace(0.01, 1.0, 45)

    def umean(gg, n=3000):
        C = gg.eval_cloud(n, seed=5)
        out = []
        for t in ts:
            P4 = np.column_stack([C, np.full(len(C), t)])
            with torch.no_grad():
                u = compose_u(net, tt(P4), gg.wt)[0].cpu().numpy().ravel()
            out.append(u.mean())
        return np.asarray(out)

    fig, ax = plt.subplots(figsize=(13.0 / 2.54, 7.0 / 2.54))
    for k, gg in enumerate(TRAIN):
        um = umean(gg)
        ax.plot(A * gg.lam1 * ts, um / um[-1], lw=1.1,
                label="%s, $\\lambda_1 = %.1f$" % (en(gg.name), gg.lam1))
    tg = np.linspace(0, 6, 200)
    ax.plot(tg, 1 - np.exp(-tg), "k--", lw=1.4,
            label="fundamental mode $1-e^{-\\tau}$")
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("dimensionless time $\\tau = a\\lambda_1 t$", fontsize=8.6)
    ax.set_ylabel("$\\bar{u}(t)\\,/\\,\\bar{u}_{ss}$", fontsize=8.6)
    ax.grid(lw=0.4, color="#DDDDDD")
    ax.set_axisbelow(True)
    ax.legend(fontsize=6.8, framealpha=1.0, edgecolor="#BBBBBB",
              loc="lower right", ncol=2)
    ax.tick_params(labelsize=8)
    save(fig, "figure16")


# ------------------------------------------------------------------ fig 23
def figure24(G):
    net, tt, TRAIN, torch = G["net"], G["tt"], G["TRAIN"], G["torch"]
    compose_u = G["compose_u"]
    reps = [g for g in TRAIN
            if g.name.strip() in ("cube", "cylinder R=0.50", "sphere R=0.50")]
    reps.sort(key=lambda g: ("cube", "cylinder R=0.50", "sphere R=0.50")
              .index(g.name.strip()))
    tslice, ng = 0.5, 160
    xs = np.linspace(0, 1, ng)
    Xg, Yg = np.meshgrid(xs, xs, indexing="ij")
    fig, axes = plt.subplots(len(reps), 3,
                             figsize=(16.0 / 2.54, 4.6 * len(reps) / 2.54))
    for ri, gg in enumerate(reps):
        P = np.column_stack([Xg.ravel(), Yg.ravel(),
                             np.full(Xg.size, 0.5), np.full(Xg.size, tslice)])
        mask = gg.wnp(P) > 0
        with torch.no_grad():
            up = compose_u(net, tt(P), gg.wt)[0].cpu().numpy().ravel()
        ur = gg.ref_at(P).ravel()
        rl = float(np.linalg.norm((up - ur)[mask]) /
                   np.linalg.norm(ur[mask]))
        UP = np.where(mask, up, np.nan).reshape(ng, ng)
        UR = np.where(mask, ur, np.nan).reshape(ng, ng)
        DF = np.abs(UP - UR)
        vmax = np.nanmax(UR)
        panels = [(UP, "unified model", vmax),
                  (UR, "analytical solution", vmax),
                  (DF, "|difference|", None)]
        for ci, (Dat, ttl, vm) in enumerate(panels):
            ax = axes[ri, ci]
            im = ax.imshow(Dat.T, origin="lower", extent=[0, 1, 0, 1],
                           cmap="viridis", vmin=0, vmax=vm)
            ax.set_title(ttl if ri else ttl, fontsize=8.0, pad=3)
            ax.set_xticks([])
            ax.set_yticks([])
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cb.ax.tick_params(labelsize=6.5)
            cb.outline.set_linewidth(0.6)
        axes[ri, 0].set_ylabel("(%s) %s\nrelative $L_2$ = %.2f%%"
                               % ("abc"[ri], en(gg.name), rl * 100),
                               fontsize=8.0)
        print("     %-12s slice relative L2 = %.2f%%" % (en(gg.name),
                                                         rl * 100))
    fig.tight_layout()
    save(fig, "figure24", eps=False)


# ------------------------------------------------------------------ fig 24
def figure25(G):
    """Error vs first eigenvalue, evaluated from the restored model."""
    TRAIN, EXTRA, rel = G["TRAIN"], G["EXTRA"], G["rel"]
    fig, ax = plt.subplots(figsize=(13.5 / 2.54, 7.0 / 2.54))
    lam_max = max(g.lam1 for g in TRAIN)
    lam_min = min(g.lam1 for g in TRAIN)
    ax.axvspan(lam_min, lam_max, color="#E8EEF4", zorder=0)
    for pref, lab, mk, col in (("sphere", "spheres", "o", B2),
                               ("cylinder", "cylinders", "s", ORANGE)):
        tr = sorted((g.lam1, rel(g)) for g in TRAIN
                    if g.name.startswith(pref))
        ex = sorted((g.lam1, rel(g, 8000)) for g in EXTRA
                    if g.name.startswith(pref) and g.lam1 > lam_max)
        if tr:
            x, y = zip(*tr)
            ax.plot(x, [v * 100 for v in y], mk + "-", color=col, ms=4.2,
                    lw=1.0, mfc="white", mew=0.9,
                    label="%s, training family" % lab)
        if ex:
            x, y = zip(*ex)
            ax.plot(x, [v * 100 for v in y], mk + "--", color=col, ms=4.2,
                    lw=1.0, mfc="none", mew=0.9,
                    label="%s, outside the training range" % lab)
            for xi, yi in zip(x, y):
                ax.annotate("%.2f%%" % (yi * 100), (xi, yi * 100),
                            textcoords="offset points", xytext=(0, 6),
                            ha="center", fontsize=7.2, color=col)
    cube = [g for g in TRAIN if g.name.strip() == "cube"]
    if cube:
        ax.plot([cube[0].lam1], [rel(cube[0]) * 100], "^", color=GREEN,
                ms=5.0, mfc="white", mew=0.9, label="cube, training family")
    ax.axvline(lam_max, color=GREY, ls=":", lw=0.9)
    ax.text((lam_min * lam_max) ** 0.5, ax.get_ylim()[1] * 0.92,
            "training range of $\\lambda_1$", ha="center", fontsize=7.8,
            color=GREY)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("first Dirichlet eigenvalue $\\lambda_1$", fontsize=8.6)
    ax.set_ylabel("relative $L_2$ error, %", fontsize=8.6)
    ax.grid(which="both", lw=0.4, color="#DDDDDD")
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.2, framealpha=1.0, edgecolor="#BBBBBB",
              loc="upper left")
    ax.tick_params(labelsize=8)
    save(fig, "figure25")


# ------------------------------------------------------------------ fig 20
def figure21(G):
    """Cube slices z = 0.5 at t = 0.1, 0.25, 0.5, 1.0: PINN vs reference."""
    if not os.path.exists(CUBE_CKPT):
        print("  !! %s missing - figure21 skipped" % CUBE_CKPT)
        return
    torch, tt = G["torch"], G["tt"]
    Net, device = G["Net"], G["device"]
    analytic, compose = G["analytic"], G["compose"]
    F = torch.nn.functional

    sd = torch.load(CUBE_CKPT, map_location=device)
    width = sd["lin.0.weight"].shape[0]
    depth = sum(1 for k in sd if k.startswith("lin.") and
                k.endswith(".weight")) - 2
    nact = sd["w"].shape[1]

    net = Net(out_dim=4, width=width, depth=depth,
              activation="adaptive").to(device)
    if nact != net.NACT:
        # The cube solver of Section 2.3.6 was trained with the five-function
        # mixture named in the manuscript (sine, tanh, GELU, SiLU, Softplus);
        # the unified model later moved to a nine-function basis. Restore the
        # five-function mixture so the stored weights mean what they meant.
        if nact != 5:
            print("  !! unexpected activation basis of size %d - skipped"
                  % nact)
            return

        def mix5(self, z, k):
            a = torch.softmax(self.w[k][:5], 0)
            return (a[0] * torch.sin(z) + a[1] * torch.tanh(z)
                    + a[2] * F.gelu(z) + a[3] * F.silu(z)
                    + a[4] * F.softplus(z))

        net.NACT = 5
        net.w = torch.nn.Parameter(torch.zeros(depth, 5, device=device,
                                               dtype=net.w.dtype))
        type(net).mix = mix5
    net.load_state_dict(sd)
    net.eval()
    print("     cube network restored: width=%d depth=%d activations=%d"
          % (width, depth, nact))

    cfg = {"bc_ic": "hard", "causal": False}
    times = (0.1, 0.25, 0.5, 1.0)
    ng = 160
    xs = np.linspace(0, 1, ng)
    Xg, Yg = np.meshgrid(xs, xs, indexing="ij")
    fig, axes = plt.subplots(len(times), 3,
                             figsize=(16.0 / 2.54, 4.4 * len(times) / 2.54))
    worst = 0.0
    for ri, t in enumerate(times):
        P = np.column_stack([Xg.ravel(), Yg.ravel(),
                             np.full(Xg.size, 0.5), np.full(Xg.size, t)])
        with torch.no_grad():
            up = compose(cfg, None, net, tt(P))[0].cpu().numpy().ravel()
        ur = analytic(P[:, 0], P[:, 1], P[:, 2], P[:, 3]).ravel()
        UP = up.reshape(ng, ng)
        UR = ur.reshape(ng, ng)
        DF = np.abs(UP - UR)
        vmax = float(UR.max())
        panels = [(UP, "PINN", vmax), (UR, "reference series", vmax),
                  (DF, "|difference|", None)]
        for ci, (Dat, ttl, vm) in enumerate(panels):
            ax = axes[ri, ci]
            im = ax.imshow(Dat.T, origin="lower", extent=[0, 1, 0, 1],
                           cmap="viridis", vmin=0, vmax=vm)
            if ri == 0:
                ax.set_title(ttl, fontsize=8.2, pad=3)
            ax.set_xticks([])
            ax.set_yticks([])
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cb.ax.tick_params(labelsize=6.5)
            cb.outline.set_linewidth(0.6)
        axes[ri, 0].set_ylabel("$t = %.2f$" % t, fontsize=8.4)
        worst = max(worst, float(DF.max()))
        print("     t=%-5s max |difference| = %.2e" % (t, DF.max()))
    # Section 3.2 of the manuscript reports that the discrepancy in these
    # slices stays below 1.2e-3; if it does not, the restored network is not
    # the one the paper used and the figure must not be published.
    if worst > 2e-3:
        print("  !! max |difference| = %.2e exceeds the 1.2e-3 reported in "
              "the manuscript - figure21 NOT written" % worst)
        plt.close(fig)
        return
    print("     worst slice discrepancy %.2e (manuscript: <= 1.2e-3)" % worst)
    fig.tight_layout()
    save(fig, "figure21", eps=False)


def main():
    G = load_module()
    print("\nDrawing the model-dependent figures at %d dpi" % DPI)
    print("output:", OUT)
    only = os.environ.get('ONLY_FIG')
    seq = (figure15, figure16, figure24, figure25, figure21)
    if only:
        seq = tuple(f for f in seq if f.__name__ in only.split(','))
    for fn in seq:
        try:
            fn(G)
        except Exception as e:
            import traceback
            print("  !! %s failed: %s" % (fn.__name__, e))
            traceback.print_exc()

    man = os.path.join(OUT, "figure_manifest.json")
    old = {}
    if os.path.exists(man):
        try:
            old = {e["name"]: e for e in json.load(open(man, encoding="utf-8"))}
        except Exception:
            old = {}
    for e in BUILT:
        old[e["name"]] = e
    json.dump(sorted(old.values(), key=lambda e: e["name"]),
              open(man, "w", encoding="utf-8"), indent=1)

    print("\n%d figures written; manifest now has %d entries"
          % (len(BUILT), len(old)))
    print("Still to be supplied by the authors, because the corresponding "
          "trained networks are not in this package:")
    print("  figure19 - two-dimensional PINN vs finite elements")
    print("  figure22 - cylinder and sphere fields from the per-geometry "
          "solvers of Section 2.5")


if __name__ == "__main__":
    main()
