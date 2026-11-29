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

"""Проверка ядра метода на произвольных формах, которых не было в обучении.
Для каждой области численно считаем:
  λ₁, λ₂  — собственные числа дискретного лапласиана (Дирихле),
  u_ss    — установившееся решение (разреженный решатель),
  C = u_ss_max·a·λ₁/q — та самая константа нормировки.
Проверяем: сохраняется ли C ≈ 1,6…1,67 для компактных тел и падает ли для вытянутых.
"""
import sys, math, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import cg, lobpcg

PI = math.pi; a_diff, q = 0.5, 1.0
c = 0.5   # центр единичного куба

# ------------------------------------------------ формы (маска внутри [0,1]³)
def m_cube(X,Y,Z):    return np.ones_like(X, bool)
def m_sph(R):         return lambda X,Y,Z: (X-c)**2+(Y-c)**2+(Z-c)**2 < R*R
def m_cyl(R,H):       return lambda X,Y,Z: ((X-c)**2+(Y-c)**2 < R*R) & (np.abs(Z-c) < H/2)
def m_box(lx,ly,lz):  return lambda X,Y,Z: (np.abs(X-c)<lx/2)&(np.abs(Y-c)<ly/2)&(np.abs(Z-c)<lz/2)
def m_ell(A,B,Cc):    return lambda X,Y,Z: ((X-c)/A)**2+((Y-c)/B)**2+((Z-c)/Cc)**2 < 1
def m_caps(R,L):      # капсула: цилиндр + две полусферы
    def f(X,Y,Z):
        r2=(X-c)**2+(Y-c)**2; dz=np.abs(Z-c)
        cyl=(r2<R*R)&(dz<L/2)
        cap=(r2+(dz-L/2)**2 < R*R)&(dz>=L/2)
        return cyl|cap
    return f
def m_Lshape(X,Y,Z):  # Г-образная деталь
    inb=(np.abs(X-c)<0.4)&(np.abs(Y-c)<0.4)&(np.abs(Z-c)<0.4)
    cut=(X>c)&(Y>c)
    return inb&(~cut)
def m_cube_hole(X,Y,Z):  # куб со сквозным цилиндрическим отверстием
    inb=(np.abs(X-c)<0.4)&(np.abs(Y-c)<0.4)&(np.abs(Z-c)<0.4)
    hole=((X-c)**2+(Y-c)**2) < 0.15**2
    return inb&(~hole)
def m_torus(Rm,rt):
    def f(X,Y,Z):
        rho=np.sqrt((X-c)**2+(Y-c)**2)
        return (rho-Rm)**2+(Z-c)**2 < rt*rt
    return f
def m_plate(h):       return m_box(0.9,0.9,h)

SHAPES = [
 ("Куб (эталон)",            m_cube,            "компактная"),
 ("Шар R=0,4 (эталон)",      m_sph(0.4),        "компактная"),
 ("Цилиндр R=0,4 H=0,8",     m_cyl(0.4,0.8),    "компактная"),
 ("Эллипсоид 0,45/0,35/0,3", m_ell(0.45,0.35,0.30), "НОВАЯ"),
 ("Эллипсоид 0,45/0,2/0,2",  m_ell(0.45,0.20,0.20), "НОВАЯ вытянутая"),
 ("Капсула R=0,22 L=0,5",    m_caps(0.22,0.5),  "НОВАЯ"),
 ("Г-образная деталь",       m_Lshape,          "НОВАЯ невыпуклая"),
 ("Куб с отверстием",        m_cube_hole,       "НОВАЯ невыпуклая"),
 ("Тор R=0,3 r=0,13",        m_torus(0.30,0.13),"НОВАЯ иной топологии"),
 ("Брус 0,9×0,9×0,45",       m_box(0.9,0.9,0.45),"НОВАЯ"),
 ("Пластина 0,9×0,9×0,2",    m_plate(0.2),      "НОВАЯ плоская"),
]

# ------------------------------------------------ дискретный лапласиан
def build(mask_fn, n=52):
    h = 1.0/(n+1); xs = np.arange(1,n+1)*h
    X,Y,Z = np.meshgrid(xs,xs,xs, indexing="ij")
    mask = mask_fn(X,Y,Z)
    idx = -np.ones((n,n,n), np.int64)
    ids = np.flatnonzero(mask); N = ids.size
    idx.flat[ids] = np.arange(N)
    rows=[np.arange(N)]; cols=[np.arange(N)]; vals=[np.full(N, 6.0/h**2)]
    for ax in range(3):
        for s_ in (1,-1):
            nb = np.roll(idx, s_, axis=ax)
            sl=[slice(None)]*3; sl[ax] = (0 if s_==1 else n-1); nb[tuple(sl)] = -1
            con = (idx>=0)&(nb>=0)
            r=idx[con]; cc=nb[con]
            rows.append(r); cols.append(cc); vals.append(np.full(r.size, -1.0/h**2))
    A = sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))), shape=(N,N))
    return A, N, h**3 * N          # матрица, число узлов, объём

def eigs(A, N, k=2):
    rng = np.random.default_rng(0)
    Xg = rng.standard_normal((N,k))
    M = sp.diags(1.0/A.diagonal())
    w,_ = lobpcg(A, Xg, M=M, tol=1e-7, maxiter=4000, largest=False)
    return np.sort(w)

def main():
    print("ПРОВЕРКА ЯДРА МЕТОДА НА ПРОИЗВОЛЬНЫХ ФОРМАХ")
    print(f"сетка 52³, a={a_diff}, q={q}; C = u_ss^max·a·λ₁/q\n")
    print(f"  {'область':<26}{'V':>7}{'λ₁':>9}{'λ₂/λ₁':>8}{'u_ss max':>11}{'C':>8}   тип")
    print("  " + "-"*86)
    res=[]
    for name, fn, kind in SHAPES:
        t0=time.time()
        A,N,V = build(fn)
        if N < 500: print(f"  {name:<26} — слишком мало узлов"); continue
        lam = eigs(A,N,2)
        # установившееся решение: A u = q/a  (A аппроксимирует -Δ)
        u, info = cg(A, np.full(N, q/a_diff), rtol=1e-10, maxiter=4000)
        if info != 0:
            raise RuntimeError(f"Poisson solve failed for {name} (CG info={info})")
        umax = float(u.max())
        C = umax*a_diff*lam[0]/q
        res.append((name,V,lam[0],lam[1]/lam[0],umax,C,kind))
        print(f"  {name:<26}{V:>7.3f}{lam[0]:>9.1f}{lam[1]/lam[0]:>8.3f}{umax:>11.5f}{C:>8.4f}   {kind}")

    print("\n" + "="*90)
    print("ВЫВОД: держится ли C в диапазоне компактных тел (1,60…1,67)?\n")
    ok=[r for r in res if 1.60<=r[5]<=1.67]; bad=[r for r in res if not(1.60<=r[5]<=1.67)]
    print(f"  в диапазоне ({len(ok)}):")
    for r in ok: print(f"     {r[0]:<26} C={r[5]:.4f}   λ₂/λ₁={r[3]:.2f}")
    print(f"  вне диапазона ({len(bad)}):")
    for r in bad:
        d=100*(r[5]-PI**2/6)/(PI**2/6)
        print(f"     {r[0]:<26} C={r[5]:.4f}   λ₂/λ₁={r[3]:.2f}   откл. от π²/6: {d:+.0f}%")
    print(f"\n  π²/6 = {PI**2/6:.4f} (шар) · π²/8 = {PI**2/8:.4f} (предел пластины)")


if __name__ == "__main__":
    main()
