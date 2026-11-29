# -*- coding: utf-8 -*-
"""Модальный анализ теплопроводности — аналог теории характеристических мод (TCM).
Моды Дирихле — свойство ФОРМЫ, источник лишь определяет, какие из них возбуждены.
Считаем точно (аналитические ряды) для параллелепипеда, шара, цилиндра.
"""
import sys, math
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from scipy.special import jn_zeros, j0, j1

PI = math.pi
a_diff, q = 0.5, 1.0          # температуропроводность и источник (как в статье)

# ---------------------------------------------------------------- параллелепипед
def box_modes(Lx, Ly, Lz, N=25):
    """Моды sin(lпx/Lx)... Возвращает список (lam, coef, phi_center, (l,m,n))."""
    out = []
    for l in range(1, N+1, 2):          # чётные не возбуждаются равномерным источником
        for m in range(1, N+1, 2):
            for n in range(1, N+1, 2):
                lam = PI**2 * (l*l/Lx**2 + m*m/Ly**2 + n*n/Lz**2)
                # c = <1,phi>/<phi,phi> = 64/(pi^3 l m n) для нечётных
                c = 64.0/(PI**3 * l*m*n)
                phi_c = math.sin(l*PI/2)*math.sin(m*PI/2)*math.sin(n*PI/2)   # значение в центре = ±1
                out.append((lam, c, phi_c, (l, m, n)))
    out.sort(key=lambda r: r[0])
    return out

# ---------------------------------------------------------------- шар
def sphere_modes(R, N=40):
    """Радиальные моды phi_n = sin(n*pi*r/R)/r; возбуждаются только они (источник сферически симметричен)."""
    out = []
    for n in range(1, N+1):
        lam = (n*PI/R)**2
        # <1,phi>/<phi,phi> для phi_n = sin(n pi r/R)/r с весом r^2 dr:
        # <1,phi> = int_0^R (sin/r) r^2 dr = R^2/(n pi) * (-1)^{n+1}
        # <phi,phi> = int_0^R sin^2 dr = R/2
        c = (R**2/(n*PI)*(-1)**(n+1)) / (R/2.0)
        phi_c = n*PI/R              # предел sin(n pi r/R)/r при r->0
        out.append((lam, c, phi_c, (n,)))
    return out

# ---------------------------------------------------------------- цилиндр
def cyl_modes(R, H, NM=12, NK=25):
    """Моды J0(alpha_m r/R)*sin(k pi z/H); равномерный источник возбуждает только нечётные k."""
    al = jn_zeros(0, NM)
    out = []
    for m, am in enumerate(al, 1):
        # радиальная часть: <1,J0>_r = int_0^R J0(am r/R) r dr = R^2 J1(am)/am
        #                   <J0,J0>_r = R^2 J1(am)^2/2
        cr = (R**2*j1(am)/am) / (R**2*j1(am)**2/2.0)
        for k in range(1, NK+1, 2):
            lam = (am/R)**2 + (k*PI/H)**2
            cz = 2.0*(1-math.cos(k*PI))/(k*PI)      # = 4/(k pi) для нечётных
            c = cr*cz
            phi_c = 1.0*math.sin(k*PI/2)            # J0(0)=1, sin в середине высоты
            out.append((lam, c, phi_c, (m, k)))
    out.sort(key=lambda r: r[0])
    return out

# ---------------------------------------------------------------- анализ
def analyse(name, modes, top=8):
    """Вклад мод в установившийся пик: A_n = q*c_n/(a*lam_n) * phi_n(центр)."""
    A = np.array([q*c/(a_diff*lam)*pc for lam, c, pc, _ in modes])
    lam = np.array([m[0] for m in modes])
    idx = np.argsort(-np.abs(A))                    # по убыванию вклада
    tot = A.sum()
    print(f"\n=== {name} ===")
    print(f"  u_ss(центр) = {tot:.6f}   λ₁ = {lam.min():.3f}   C = u_ss·a·λ₁/q = {tot*a_diff*lam.min()/q:.4f}")
    print(f"  {'мода':<12}{'λ':>10}{'вклад':>12}{'доля,%':>9}{'накопл,%':>10}{'τ=1/(aλ)':>11}")
    run = 0.0
    for r, i in enumerate(idx[:top]):
        run += A[i]
        print(f"  {str(modes[i][3]):<12}{lam[i]:>10.2f}{A[i]:>12.6f}{100*A[i]/tot:>9.2f}{100*run/tot:>10.2f}{1/(a_diff*lam[i]):>11.4f}")
    # сколько мод нужно для заданной точности
    cum = np.cumsum(A[idx])/tot
    for thr in (0.90, 0.99, 0.999):
        k = int(np.searchsorted(cum, thr)+1)
        print(f"  мод для {100*thr:.1f}% пика: {k}")
    # спектральная щель
    ls = np.sort(lam)
    print(f"  спектральная щель λ₂/λ₁ = {ls[1]/ls[0]:.3f}")
    return dict(name=name, u_ss=tot, lam1=lam.min(), C=tot*a_diff*lam.min()/q,
                gap=ls[1]/ls[0], A=A, lam=lam, idx=idx)

if __name__ == "__main__":
    print("МОДАЛЬНЫЙ АНАЛИЗ ТЕПЛОПРОВОДНОСТИ (аналог характеристических мод)")
    print(f"a = {a_diff}, q = {q}, равномерный источник, нулевая температура на границе")
    res = []
    res.append(analyse("Куб 1×1×1",            box_modes(1, 1, 1)))
    res.append(analyse("Брус 1×1×0.5",         box_modes(1, 1, 0.5)))
    res.append(analyse("Брус 1×0.5×0.25",      box_modes(1, 0.5, 0.25)))
    res.append(analyse("Пластина 1×1×0.2",     box_modes(1, 1, 0.2)))
    res.append(analyse("Шар R=0.5",            sphere_modes(0.5)))
    res.append(analyse("Цилиндр R=0.5 H=1",    cyl_modes(0.5, 1.0)))
    res.append(analyse("Цилиндр R=0.25 H=1",   cyl_modes(0.25, 1.0)))

    print("\n\n=== СВОДКА: универсальность константы C ===")
    print(f"  {'форма':<22}{'λ₁':>9}{'u_ss':>10}{'C':>9}{'λ₂/λ₁':>9}{'мод до 99%':>12}")
    for r in res:
        cum = np.cumsum(r["A"][r["idx"]])/r["u_ss"]
        k99 = int(np.searchsorted(cum, 0.99)+1)
        print(f"  {r['name']:<22}{r['lam1']:>9.2f}{r['u_ss']:>10.5f}{r['C']:>9.4f}{r['gap']:>9.3f}{k99:>12}")
