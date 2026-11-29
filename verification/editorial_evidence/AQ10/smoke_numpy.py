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

"""Numpy-only проверка ядра E4: аналитические ряды (u0=0) vs маскированный МКР,
физические инварианты (установившийся режим), корректность функций w.
Torch/scipy тут нет, поэтому цилиндр (Бессель) не проверяется — только куб и шар."""
import os, re, math
import numpy as np

A_COEFF, Q_SOURCE, PI = 0.5, 1.0, math.pi
SAVE_DIR = "_smoke_tmp"; os.makedirs(SAVE_DIR, exist_ok=True)
import time

# --- вытащить исходники нужных функций прямо из k1_parts_c.py (без расхождения с ноутбуком) ---
ns = {}
parts_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../legacy_supplement/notebook/parts/k1_parts_c.py")
with open(parts_path, encoding="utf-8") as f:
    exec(compile(f.read(), parts_path, "exec"), ns)
CELLS = ns["CELLS"]
# первая code-ячейка Части C = эталоны + МКР
src = next(s for k, s in CELLS if k == "code" and "def fdm_masked" in s)
# заглушки вместо scipy (цилиндр не тестируем) + подмена SAVE_DIR
src = src.replace("from scipy.special import j0 as _j0, j1 as _j1, jn_zeros",
                  "_j0=_j1=lambda x: np.ones_like(np.asarray(x,dtype=float)); "
                  "jn_zeros=lambda a,b: np.arange(1,b+1,dtype=float)")
g = {"np": np, "math": math, "A_COEFF": A_COEFF, "Q_SOURCE": Q_SOURCE, "PI": PI,
     "SAVE_DIR": SAVE_DIR, "time": time, "os": os}
exec(compile(src, "cellC", "exec"), g)
cube0_at = g["cube0_at"]; sph0_at = g["sph0_at"]
fdm_masked = g["fdm_masked"]; trilinear = g["trilinear"]

# w-функции (вторая часть E4b) — определим здесь идентично ноутбуку
CTR = 0.5
def w_cube_np(P):
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    return 64.0 * x * (1 - x) * y * (1 - y) * z * (1 - z)
def w_sph_np(P, R=0.5):
    rr2 = (P[:, 0] - .5)**2 + (P[:, 1] - .5)**2 + (P[:, 2] - .5)**2
    return 1.0 - rr2 / R**2
def w_ell_np(P, ax=(0.5, 0.4, 0.3)):
    f2 = ((P[:, 0]-CTR)/ax[0])**2 + ((P[:, 1]-CTR)/ax[1])**2 + ((P[:, 2]-CTR)/ax[2])**2
    return 1.0 - f2

ok = True
def check(name, cond, detail=""):
    global ok
    print(("  OK  " if cond else " FAIL ") + name + ("" if not detail else "  | " + detail))
    ok = ok and cond

print("="*70); print("1. Функции расстояния w: >0 внутри, =0 на границе, <0 снаружи")
# куб: центр=1, грань=0, снаружи<0
print_pts = np.array([[.5,.5,.5,0],[0.,.5,.5,0],[1.,.5,.5,0],[-.1,.5,.5,0]])
wc = w_cube_np(print_pts)
check("куб: центр w=1", abs(wc[0]-1.0) < 1e-9, "w=%.3f"%wc[0])
check("куб: грань x=0 w=0", abs(wc[1]) < 1e-12, "w=%.2e"%wc[1])
check("куб: грань x=1 w=0", abs(wc[2]) < 1e-12, "w=%.2e"%wc[2])
ws = w_sph_np(print_pts)
check("шар: центр w=1", abs(ws[0]-1.0) < 1e-9, "w=%.3f"%ws[0])
check("шар: поверхность (x=0,r=0.5) w=0", abs(ws[1]) < 1e-12, "w=%.2e"%ws[1])
check("шар: снаружи w<0", ws[3] < 0, "w=%.3f"%ws[3])
we = w_ell_np(np.array([[.5,.5,.5,0],[0.,.5,.5,0],[.5,.1,.5,0],[.5,.5,.2,0]]))
check("эллипсоид: центр w=1", abs(we[0]-1)<1e-9)
check("эллипсоид: вершина x (a=0.5) w=0", abs(we[1])<1e-12, "w=%.2e"%we[1])
check("эллипсоид: вершина y (b=0.4) w=0", abs(we[2])<1e-12, "w=%.2e"%we[2])
check("эллипсоид: вершина z (c=0.3) w=0", abs(we[3])<1e-12, "w=%.2e"%we[3])

print("="*70); print("2. Аналитика при u0=0: рост от 0 и выход на установившийся режим")
# куб: u(t=0)=0 всюду
Pc0 = np.random.default_rng(1).random((200,3)); Pc0 = np.column_stack([Pc0, np.zeros(200)])
check("куб: u(t=0)=0", np.max(np.abs(cube0_at(Pc0))) < 1e-12, "max=%.2e"%np.max(np.abs(cube0_at(Pc0))))
# куб: монотонный рост центра со временем
tc = np.linspace(0,1,6)
uc = cube0_at(np.column_stack([np.full(6,.5),np.full(6,.5),np.full(6,.5),tc])).ravel()
check("куб: центр растёт со временем", np.all(np.diff(uc) > 0), "u=%s"%np.round(uc,4).tolist())
# шар: установившийся профиль u_ss(r)=(q/6a)(R^2-r^2); в центре qR^2/(6a)=0.08333
# (в самом центре r=0 ряд u=w/r даёт 0/0 -> берём малое r=0.02, как и реальные точки)
us_near = sph0_at(np.array([[.5+0.02,.5,.5,50.0]])).ravel()[0]
steady_near = Q_SOURCE*(0.5**2-0.02**2)/(6*A_COEFF)
check("шар: стац. профиль u_ss(r) при r=0.02", abs(us_near-steady_near) < 2e-3,
      "ряд=%.5f, теор=%.5f"%(us_near,steady_near))
# шар: u(t=0)=0
Ps0 = np.random.default_rng(2).random((300,3))
Ps0 = Ps0[w_sph_np(np.column_stack([Ps0,np.zeros(len(Ps0))]))>0][:100]
check("шар: u(t=0)=0", np.max(np.abs(sph0_at(np.column_stack([Ps0,np.zeros(len(Ps0))])))) < 1e-9)

print("="*70); print("3. КЛЮЧЕВОЕ: маскированный МКР (шар) против точного ряда — независимая сверка")
print("   (полное облако vs только интерьер w>0.05; проверяем сходимость N=48 -> N=64)")
rng = np.random.default_rng(7)
Pc = rng.random((60000,3)); wPc = w_sph_np(np.column_stack([Pc,np.zeros(len(Pc))]))
Pc = Pc[wPc>0][:8000]; wsel = w_sph_np(np.column_stack([Pc,np.zeros(len(Pc))]))>0.05
ERR = {}
for NS in (48,64):
    t0=time.time(); gg, inside, snaps = fdm_masked(w_sph_np, Nspace=NS, save_t=(0.25,0.5,1.0))
    full=[]; inr=[]
    for tv in (0.25,0.5,1.0):
        P4 = np.column_stack([Pc, np.full(len(Pc),tv)])
        uf = trilinear(gg, snaps[tv], P4); ua = sph0_at(P4).ravel()
        full.append(np.linalg.norm(uf-ua)/np.linalg.norm(ua))
        inr.append(np.linalg.norm(uf[wsel]-ua[wsel])/np.linalg.norm(ua[wsel]))
    print("   N=%d (%.0f c): полное relL2=%s | интерьер=%s"%(
          NS,time.time()-t0,["%.4f"%x for x in full],["%.4f"%x for x in inr]))
    ERR[NS]=max(inr)
# ключевое: ошибка staircase ~ O(h) (ratio ~ 64/48 = 1.33), поэтому в ноутбуке для эллипсоида
# берётся Ричардсон 4*u64-3*u48 (validated в smoke_richardson.py: 0.82%). Здесь проверяем именно
# первопорядковую сходимость — то, что даёт основание для экстраполяции.
ratio = ERR[48]/ERR[64]
check("шар: МКР сходится (N=64 точнее N=48)", ERR[64] < ERR[48], "%.4f -> %.4f"%(ERR[48],ERR[64]))
check("шар: ошибка ~ O(h) (ratio 1.2-1.45 => Ричардсон применим)", 1.2 < ratio < 1.45,
      "ratio=%.3f (ожидается ~64/48=1.33)"%ratio)

print("="*70); print("4. Маскированный МКР (эллипсоид) считается и физичен (max растёт, >0 внутри)")
gg2, ins2, sn2 = fdm_masked(w_ell_np, Nspace=48, save_t=(0.25,0.5,1.0))
mx = [float(np.nanmax(sn2[tv])) for tv in (0.25,0.5,1.0)]
check("эллипсоид: поле растёт во времени", mx[0] < mx[1] < mx[2], "max=%s"%np.round(mx,4).tolist())
check("эллипсоид: поле неотрицательно", all(np.nanmin(sn2[tv])>=0 for tv in (0.25,0.5,1.0)))
check("эллипсоид: маска непуста", int(ins2.sum())>0, "узлов внутри=%d"%int(ins2.sum()))

print("="*70)
print("ИТОГ:", "ВСЁ OK — ядро E4 (аналитика + маскированный МКР) согласовано" if ok else "ЕСТЬ ОШИБКИ — см. FAIL выше")
import shutil; shutil.rmtree(SAVE_DIR, ignore_errors=True)
