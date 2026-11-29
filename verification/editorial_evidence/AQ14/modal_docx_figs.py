# -*- coding: utf-8 -*-
"""Рисунки к отдельному документу по модальному анализу — по одному на панель.

Исходный save_k1/MODAL_analysis.png был собран в одну строку из трёх панелей
шириной 34 см при 135 dpi: в документе на ширине 16 см подписи станут нечитаемы.
Поэтому панели разводятся по отдельным рисункам шириной 12 см при ровно 300 dpi.
"""
import sys, os, math, json
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from modal_analysis import box_modes, sphere_modes, cyl_modes, a_diff, q

OUT = "K1_ИТОГ/модальный_анализ"
WIDTH_CM, DPI = 12.0, 300
PI = math.pi
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.linewidth": 0.8})
os.makedirs(OUT, exist_ok=True)


def stats(modes):
    A = np.array([q * c / (a_diff * l) * p for l, c, p, _ in modes])
    lam = np.array([m[0] for m in modes])
    o = np.argsort(lam)
    A, lam = A[o], lam[o]
    return dict(C=A.sum() * a_diff * lam[0] / q, C1=A[0] * a_diff * lam[0] / q,
                MS1=abs(A[0]) / np.abs(A).sum(), gap=lam[1] / lam[0],
                lam1=lam[0], A=A, lam=lam)


def save(fig, name):
    """Сохранение ровно в 300 dpi: рендер вдвое крупнее и уменьшение Ланцошем."""
    tmp = os.path.join(OUT, name + "_tmp.png")
    fig.savefig(tmp, dpi=600, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    im = Image.open(tmp).convert("RGB")
    tw = int(round(DPI * WIDTH_CM / 2.54))
    th = int(round(tw * im.size[1] / im.size[0]))
    out = im.resize((tw, th), Image.LANCZOS)
    out.save(os.path.join(OUT, name + ".png"), dpi=(DPI, DPI), optimize=True)
    out.save(os.path.join(OUT, name + ".tif"), compression="tiff_lzw", dpi=(DPI, DPI))
    os.remove(tmp)
    print(f"  {name}: {tw}×{th} при {WIDTH_CM} см = {tw / (WIDTH_CM / 2.54):.0f} dpi")


FS = (WIDTH_CM / 2.54, WIDTH_CM / 2.54 * 0.66)
SETS = [("бруски 1×1×h", [box_modes(1, 1, h) for h in (1, .7, .5, .3, .2, .1)], "#0A5A82", "o"),
        ("цилиндры R, H = 1", [cyl_modes(r, 1.0) for r in (.5, .4, .3, .25, .2)], "#E8833A", "s"),
        ("шары", [sphere_modes(r) for r in (.5, .35, .25)], "#2e8b57", "^")]

# --------------------------------------------------- 1. C от значимости моды
fig, ax = plt.subplots(figsize=FS)
for lab, ms, col, mk in SETS:
    S = [stats(m) for m in ms]
    ax.plot([s["MS1"] for s in S], [s["C"] for s in S], mk + "-", color=col,
            ms=6, lw=1.5, mfc="white", mew=1.4, label=lab)
ax.axhline(PI**2 / 6, ls="--", c="#888", lw=1.0)
ax.text(0.30, PI**2 / 6 + 0.012, "π²/6 — компактное тело", fontsize=8, color="#555")
ax.axhline(PI**2 / 8, ls=":", c="#888", lw=1.0)
ax.text(0.30, PI**2 / 8 + 0.012, "π²/8 — предел пластины (1D)", fontsize=8, color="#555")
ax.set_xlabel("модальная значимость первой моды MS₁")
ax.set_ylabel("C = u_ss·a·λ₁ / q")
ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=.25)
save(fig, "modal_fig1_C_ot_MS1")

# ------------------------------------------------- 2. инвариант класса формы
fig, ax = plt.subplots(figsize=FS)
FAMS = [("параллелепипед\n(любые пропорции)", [box_modes(1, 1, h) for h in (1, .7, .5, .3, .2, .1)], "#0A5A82"),
        ("цилиндр\n(любые R, H)", [cyl_modes(r, h) for r, h in ((.5, 1), (.5, .7), (.4, 1), (.3, 1), (.2, 1))], "#E8833A"),
        ("шар\n(любой R)", [sphere_modes(r) for r in (.5, .35, .25)], "#2e8b57")]
for i, (lab, ms, col) in enumerate(FAMS):
    S = [stats(m) for m in ms]
    ax.scatter([i] * len(S), [s["C1"] for s in S], s=90, color=col, zorder=3, marker="o")
    ax.scatter([i] * len(S), [s["C"] for s in S], s=55, facecolors="none",
               edgecolors=col, zorder=3, marker="s")
    ax.text(i, S[0]["C1"] + 0.05, "%.4f" % S[0]["C1"], ha="center", fontsize=9,
            weight="bold", color=col)
ax.set_xticks(range(3)); ax.set_xticklabels([f[0] for f in FAMS], fontsize=8)
ax.set_ylabel("значение константы")
ax.text(0.02, 0.05, "● C₁ — одномодовая,  □ C — точная", transform=ax.transAxes,
        fontsize=8, color="#444")
ax.grid(alpha=.25, axis="y"); ax.set_ylim(1.15, 2.25)
save(fig, "modal_fig2_invariant_klassa")

# ------------------------------------------------------- 3. сколько мод нужно
fig, ax = plt.subplots(figsize=FS)
for lab, m, col, mk in [("шар R = 0,5 (компактный)", sphere_modes(0.5), "#2e8b57", "^"),
                        ("куб", box_modes(1, 1, 1), "#0A5A82", "o"),
                        ("пластина 1×1×0,2", box_modes(1, 1, 0.2), "#E8833A", "s")]:
    s = stats(m); A = s["A"]; o = np.argsort(-np.abs(A))
    cum = np.cumsum(np.abs(A[o])) / np.abs(A).sum()
    ax.plot(np.arange(1, min(31, len(cum) + 1)), cum[:30], mk + "-", ms=4,
            color=col, lw=1.5, mfc="white", mew=1.0, label=lab)
ax.axhline(0.99, ls=":", c="#888")
ax.set_xlabel("число учтённых мод"); ax.set_ylabel("накопленная доля вклада")
ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=.25); ax.set_xlim(0, 30)
save(fig, "modal_fig3_skolko_mod")

# ------------------------------------------- 4. переход пластины от 3D к 1D
fig, ax = plt.subplots(figsize=FS)
hs = [1.0, .7, .5, .4, .3, .25, .2, .15, .1, .07, .05]
S = [stats(box_modes(1, 1, h)) for h in hs]
ax.plot(hs, [s["C"] for s in S], "o-", color="#0A5A82", ms=5, lw=1.5,
        mfc="white", mew=1.4, label="пластина 1×1×h")
ax.axhline(PI**2 / 8, ls=":", c="#888", lw=1.2)
ax.text(0.99, PI**2 / 8 + 0.010, "π²/8 ≈ 1,2337 — предел бесконечной пластины",
        fontsize=8, color="#555", ha="right")
ax.axhline(PI**2 / 6, ls="--", c="#888", lw=1.0)
ax.text(0.03, PI**2 / 6 + 0.010, "π²/6 ≈ 1,6449 — шар", fontsize=8, color="#555")
ax.set_xlabel("толщина h"); ax.set_ylabel("C = u_ss·a·λ₁ / q")
ax.set_xlim(0, 1.05); ax.set_ylim(1.20, 1.71)
ax.legend(fontsize=8, loc="center right"); ax.grid(alpha=.25)
save(fig, "modal_fig4_perehod_plastiny")

# ------------------------------------------------------ числа для документа
rows = []
for lab, ms in [("Куб 1×1×1", box_modes(1, 1, 1)), ("Брус 1×1×0,7", box_modes(1, 1, .7)),
                ("Брус 1×1×0,5", box_modes(1, 1, .5)), ("Брус 1×1×0,3", box_modes(1, 1, .3)),
                ("Пластина 1×1×0,2", box_modes(1, 1, .2)), ("Пластина 1×1×0,1", box_modes(1, 1, .1)),
                ("Брус 1×0,5×0,25", box_modes(1, .5, .25)),
                ("Шар R = 0,5", sphere_modes(.5)), ("Шар R = 0,25", sphere_modes(.25)),
                ("Цилиндр R = 0,5, H = 1", cyl_modes(.5, 1)),
                ("Цилиндр R = 0,5, H = 0,7", cyl_modes(.5, .7)),
                ("Цилиндр R = 0,4, H = 1", cyl_modes(.4, 1)),
                ("Цилиндр R = 0,3, H = 1", cyl_modes(.3, 1)),
                ("Цилиндр R = 0,25, H = 1", cyl_modes(.25, 1)),
                ("Цилиндр R = 0,2, H = 1", cyl_modes(.2, 1))]:
    s = stats(ms)
    A = s["A"]; o = np.argsort(-np.abs(A))
    cum = np.cumsum(np.abs(A[o])) / np.abs(A).sum()
    n99 = int(np.argmax(cum >= 0.99) + 1)
    rows.append(dict(shape=lab, lam1=round(float(s["lam1"]), 2),
                     gap=round(float(s["gap"]), 3), C1=round(float(s["C1"]), 4),
                     C=round(float(s["C"]), 4), MS1=round(float(s["MS1"]), 3), n99=n99))
json.dump(rows, open(os.path.join(OUT, "modal_tablica.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"\nтаблица из {len(rows)} строк -> {OUT}/modal_tablica.json")
