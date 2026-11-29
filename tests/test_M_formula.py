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

"""Проверка гипотезы: можно ли посчитать M формулой M = -λ₁/Δw, без сети?

Вывод уравнения для M (стационар):
    u_ss = (q/(a·λ₁))·w·M   и   -a·Δu_ss = q
 => Δ(w·M) = -λ₁                                        (*)
Разворачивая:  M·Δw + 2·∇w·∇M + w·ΔM = -λ₁
Если M = const, остаётся  M·Δw = -λ₁  =>  M = -λ₁/Δw,
но это законно ТОЛЬКО когда Δw = const.
"""
import sys, math
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import cg

PI = math.pi; a, q = 0.5, 1.0; c = 0.5

# ---------- аналитический Δw ----------
def lap_w_sphere(X, Y, Z, R):          # w = 1 - r²/R²
    return np.full(X.shape, -6.0/R**2)  # Δw = const !
def lap_w_cube(X, Y, Z):               # w = 64·x(1-x)y(1-y)z(1-z)
    fx, fy, fz = X*(1-X), Y*(1-Y), Z*(1-Z)
    return 64.0*(-2.0)*(fy*fz + fx*fz + fx*fy)   # НЕ const
def w_sphere(X, Y, Z, R): return 1 - ((X-c)**2+(Y-c)**2+(Z-c)**2)/R**2
def w_cube(X, Y, Z):      return 64*X*(1-X)*Y*(1-Y)*Z*(1-Z)

# ---------- численное u_ss ----------
def solve_uss(mask_fn, n=60):
    h = 1.0/(n+1); xs = np.arange(1, n+1)*h
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    mask = mask_fn(X, Y, Z)
    idx = -np.ones((n,n,n), np.int64); ids = np.flatnonzero(mask); N = ids.size
    idx.flat[ids] = np.arange(N)
    rows=[np.arange(N)]; cols=[np.arange(N)]; vals=[np.full(N, 6.0/h**2)]
    for ax_ in range(3):
        for s_ in (1,-1):
            nb = np.roll(idx, s_, axis=ax_)
            sl=[slice(None)]*3; sl[ax_]=(0 if s_==1 else n-1); nb[tuple(sl)]=-1
            con=(idx>=0)&(nb>=0); r=idx[con]; cc=nb[con]
            rows.append(r); cols.append(cc); vals.append(np.full(r.size,-1.0/h**2))
    A = sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(N,N))
    u, info = cg(A, np.full(N, q/a), rtol=1e-10, maxiter=4000)
    if info != 0:
        raise RuntimeError(f"Poisson solve failed to converge (CG info={info})")
    U = np.full((n,n,n), np.nan); U.flat[ids] = u
    return X, Y, Z, mask, U

print("ПРОВЕРКА: M = −λ₁/Δw — работает ли?\n")
print("Уравнение для M (стационар):  Δ(w·M) = −λ₁")
print("Если M = const:  M = −λ₁/Δw, но только при Δw = const\n")
print("="*76)

# ---------------- ШАР ----------------
R = 0.4; lam1 = (PI/R)**2
X,Y,Z,mask,U = solve_uss(lambda x,y,z: (x-c)**2+(y-c)**2+(z-c)**2 < R*R)
W = w_sphere(X,Y,Z,R); DW = lap_w_sphere(X,Y,Z,R)
core = mask & (W > 0.25)                       # подальше от границы: там w мало и деление шумит
M_true = U/((q/(a*lam1))*W)
M_form = -lam1/DW
print(f"\nШАР R={R}:   λ₁ = {lam1:.3f},   Δw = {DW[0,0,0]:.3f} = −6/R²  → КОНСТАНТА")
print(f"  M по формуле −λ₁/Δw : {M_form[0,0,0]:.4f}")
print(f"  M из дискретного решения: {np.nanmean(M_true[core]):.4f}  (разброс ±{np.nanstd(M_true[core]):.4f})")
print(f"  π²/6 = {PI**2/6:.4f}")
print("  ВЫВОД: аналитическое значение равно π²/6. Дискретная маска даёт приближение.")

# ---------------- КУБ ----------------
lam1c = 3*PI**2
X,Y,Z,mask,U = solve_uss(lambda x,y,z: np.ones_like(x, bool))
W = w_cube(X,Y,Z); DW = lap_w_cube(X,Y,Z)
core = mask & (W > 0.25)
M_true = U/((q/(a*lam1c))*W)
M_form = -lam1c/DW
i = (X.shape[0]//2,)*3
print(f"\nКУБ:   λ₁ = {lam1c:.3f},   Δw в центре = {DW[i]:.2f},  у края = {DW[0,0,0]:.2f}  → НЕ константа")
print(f"  M по формуле −λ₁/Δw : в центре {M_form[i]:.4f},  диапазон {np.nanmin(M_form[core]):.3f}…{np.nanmax(M_form[core]):.3f}")
print(f"  M из дискретного решения: в центре {M_true[i]:.4f},  диапазон {np.nanmin(M_true[core]):.3f}…{np.nanmax(M_true[core]):.3f}")
err = 100*abs(M_form[i]-M_true[i])/M_true[i]
print(f"  расхождение в центре: {err:.1f} %   (π²/8 = {PI**2/8:.4f} — вот что даёт формула)")
d = np.abs(M_form-M_true)/np.abs(M_true)
print(f"  средняя относительная ошибка формулы по объёму: {100*np.nanmean(d[core]):.1f} %")
print("  ВЫВОД: формула НЕВЕРНА — Δw не постоянна, M не константа.")

print("\n" + "="*76)
print("ИТОГ: M = −λ₁/Δw следует при предположении M = const и Δw = const.")
print("Это выполняется только для шара (и слоя/бесконечного цилиндра).")
print("В общем случае M решает уравнение M·Δw + 2∇w·∇M + w·ΔM = −λ₁,")
print("которое по сложности эквивалентно исходной задаче.")
