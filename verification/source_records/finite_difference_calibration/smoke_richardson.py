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

"""Проверка: Ричардсон-экстраполяция маскированного МКР (4*u64 - 3*u48) как эталон.
Ошибка staircase-Дирихле ~ O(h), поэтому экстраполяция по двум сеткам должна дать <1.5%.
Тестируем на шаре (есть точный ряд); если работает — тот же приём годится для эллипсоида."""
import os, math, time
import numpy as np

A_COEFF, Q_SOURCE, PI = 0.5, 1.0, math.pi
SAVE_DIR = "_smoke_tmp2"; os.makedirs(SAVE_DIR, exist_ok=True)

ns = {}
parts_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../legacy_supplement/notebook/parts/k1_parts_c.py")
with open(parts_path, encoding="utf-8") as f:
    exec(compile(f.read(), parts_path, "exec"), ns)
src = next(s for k, s in ns["CELLS"] if k == "code" and "def fdm_masked" in s)
src = src.replace("from scipy.special import j0 as _j0, j1 as _j1, jn_zeros",
                  "_j0=_j1=lambda x: np.ones_like(np.asarray(x,dtype=float)); "
                  "jn_zeros=lambda a,b: np.arange(1,b+1,dtype=float)")
g = {"np": np, "math": math, "A_COEFF": A_COEFF, "Q_SOURCE": Q_SOURCE, "PI": PI,
     "SAVE_DIR": SAVE_DIR, "time": time, "os": os}
exec(compile(src, "cellC", "exec"), g)
sph0_at = g["sph0_at"]; fdm_masked = g["fdm_masked"]; trilinear = g["trilinear"]
def w_sph_np(P, R=0.5):
    return 1.0 - ((P[:,0]-.5)**2 + (P[:,1]-.5)**2 + (P[:,2]-.5)**2)/R**2

# сетки
t0=time.time(); g48,_,s48 = fdm_masked(w_sph_np, Nspace=48, save_t=(0.25,0.5,1.0)); print("N=48: %.0f c"%(time.time()-t0))
t0=time.time(); g64,_,s64 = fdm_masked(w_sph_np, Nspace=64, save_t=(0.25,0.5,1.0)); print("N=64: %.0f c"%(time.time()-t0))

rng = np.random.default_rng(7)
Pc = rng.random((60000,3)); Pc = Pc[w_sph_np(np.column_stack([Pc,np.zeros(len(Pc))]))>0][:8000]
wv = w_sph_np(np.column_stack([Pc,np.zeros(len(Pc))])); inr = wv>0.05

print("\nЭталон               t=0.25   t=0.50   t=1.00   (relL2 vs точный ряд, %)")
def line(name, fn):
    row=[]
    for tv in (0.25,0.5,1.0):
        P4=np.column_stack([Pc,np.full(len(Pc),tv)])
        uref=fn(tv,P4); ua=sph0_at(P4).ravel()
        row.append(100*np.linalg.norm((uref-ua)[inr])/np.linalg.norm(ua[inr]))
    print("  %-18s %7.3f  %7.3f  %7.3f"%(name,*row)); return max(row)
e48 = line("МКР N=48",       lambda tv,P: trilinear(g48,s48[tv],P))
e64 = line("МКР N=64",       lambda tv,P: trilinear(g64,s64[tv],P))
eRi = line("Ричардсон 4·64−3·48", lambda tv,P: 4*trilinear(g64,s64[tv],P)-3*trilinear(g48,s48[tv],P))

print("\nВывод:")
print("  N=64 интерьер:   %.2f %%"%e64)
print("  Ричардсон:       %.2f %%  (улучшение x%.1f)"%(eRi, e64/max(eRi,1e-9)))
print("  ", "OK — Ричардсон даёт эталон <1.5%%, годен для эллипсоида" if eRi<1.5
      else "Ричардсон помог слабо (%.2f%%) — эллипсоид оставить качественным + опора на цилиндр R=0.35"%eRi)
import shutil; shutil.rmtree(SAVE_DIR, ignore_errors=True)
