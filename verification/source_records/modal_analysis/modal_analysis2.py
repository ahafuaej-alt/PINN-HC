# -*- coding: utf-8 -*-
"""Модальный анализ, часть 2: что определяет константу C и когда работает одномодовое приближение.
Аналог «modal significance» из теории характеристических мод."""
import sys, math
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from scipy.special import jn_zeros, j1
from modal_analysis import box_modes, sphere_modes, cyl_modes, a_diff, q

PI = math.pi

def stats(modes):
    """A_n — вклад моды в пик; возвращает сводку."""
    A = np.array([q*c/(a_diff*lam)*pc for lam, c, pc, _ in modes])
    lam = np.array([m[0] for m in modes])
    o = np.argsort(lam)
    A, lam = A[o], lam[o]
    u = A.sum()
    lam1 = lam[0]
    C = u*a_diff*lam1/q                       # точная константа
    C1 = A[0]*a_diff*lam1/q                   # одномодовое приближение
    # сколько мод для 99 % (по убыванию |вклада|)
    idx = np.argsort(-np.abs(A))
    k99 = int(np.searchsorted(np.cumsum(A[idx])/u, 0.99)+1)
    # «модальная значимость» первой моды: доля первой моды в полной энергии вкладов
    MS1 = abs(A[0])/np.abs(A).sum()
    return dict(u=u, lam1=lam1, C=C, C1=C1, ratio=C/C1, gap=lam[1]/lam[0], k99=k99, MS1=MS1)

CASES = [
 ("Куб 1×1×1",          lambda: box_modes(1,1,1)),
 ("Брус 1×1×0,7",       lambda: box_modes(1,1,0.7)),
 ("Брус 1×1×0,5",       lambda: box_modes(1,1,0.5)),
 ("Брус 1×1×0,3",       lambda: box_modes(1,1,0.3)),
 ("Пластина 1×1×0,2",   lambda: box_modes(1,1,0.2)),
 ("Пластина 1×1×0,1",   lambda: box_modes(1,1,0.1)),
 ("Брус 1×0,5×0,25",    lambda: box_modes(1,0.5,0.25)),
 ("Шар R=0,5",          lambda: sphere_modes(0.5)),
 ("Шар R=0,25",         lambda: sphere_modes(0.25)),
 ("Цил R=0,5 H=1",      lambda: cyl_modes(0.5,1.0)),
 ("Цил R=0,5 H=0,7",    lambda: cyl_modes(0.5,0.7)),   # ← форма, сломавшая PINN-перенос
 ("Цил R=0,4 H=1",      lambda: cyl_modes(0.4,1.0)),
 ("Цил R=0,3 H=1",      lambda: cyl_modes(0.3,1.0)),
 ("Цил R=0,25 H=1",     lambda: cyl_modes(0.25,1.0)),
 ("Цил R=0,2 H=1",      lambda: cyl_modes(0.2,1.0)),
]

print("ЧТО ОПРЕДЕЛЯЕТ КОНСТАНТУ C = u_ss·a·λ₁/q")
print("C₁ — одномодовое приближение (только первая мода), C — точное значение\n")
print(f"  {'форма':<20}{'λ₁':>9}{'λ₂/λ₁':>8}{'C₁':>8}{'C':>8}{'C/C₁':>8}{'MS₁':>7}{'мод 99%':>9}")
R = []
for name, f in CASES:
    s = stats(f()); R.append((name, s))
    print(f"  {name:<20}{s['lam1']:>9.2f}{s['gap']:>8.3f}{s['C1']:>8.4f}{s['C']:>8.4f}"
          f"{s['ratio']:>8.4f}{s['MS1']:>7.3f}{s['k99']:>9}")

print("\n\n=== ПРЕДЕЛЬНЫЕ СЛУЧАИ (аналитика) ===")
print(f"  бесконечная пластина (1D):  C = π²/8 = {PI**2/8:.4f}")
print(f"  шар:                        C = π²/6 = {PI**2/6:.4f}   (точно, любой R)")
print(f"  куб:                        C = {stats(box_modes(1,1,1))['C']:.4f}")

# --- связь C с «компактностью»: сравним с 1D-пределом
print("\n=== C для семейства пластин: переход 3D → 1D ===")
print(f"  {'толщина h':>10}{'λ₁':>10}{'C':>9}{'откл. от π²/8':>15}")
for h in (1.0, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05):
    s = stats(box_modes(1, 1, h))
    print(f"  {h:>10.2f}{s['lam1']:>10.2f}{s['C']:>9.4f}{100*(s['C']-PI**2/8)/(PI**2/8):>14.1f}%")

# --- насколько «одномодова» форма во ВРЕМЕНИ
print("\n=== Во времени: доля первой моды в среднем поле u(t) ===")
print("   (одномодовое приближение хуже всего на раннем прогреве)")
def mode_frac(modes, t):
    A = np.array([q*c/(a_diff*lam)*pc for lam, c, pc, _ in modes])
    lam = np.array([m[0] for m in modes])
    f = A*(1-np.exp(-a_diff*lam*t))
    o = np.argsort(lam)
    return abs(f[o][0])/max(abs(f.sum()), 1e-30)
for name in ("Шар R=0,5", "Куб 1×1×1", "Пластина 1×1×0,2"):
    m = dict(CASES)[name]()
    tau1 = 1/(a_diff*stats(m)['lam1'])
    row = "  %-18s" % name
    for k in (0.05, 0.2, 0.5, 1.0, 3.0):
        row += "  τ×%.2f: %5.1f%%" % (k, 100*mode_frac(m, k*tau1))
    print(row)
