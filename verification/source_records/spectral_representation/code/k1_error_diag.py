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

"""Where the unified model's error comes from (Section 2.6.1).

Global and interior (w > 0.1) error; a systematic scale u_pred = c*u_ref
against a shape error; breakdown by w, by radius and by time; sign of bias.
"""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
from _nbcells import run_cells
import numpy as np, torch

# Output directory: set K1_OUT to override (deposited copy has no
# absolute paths).
K1_OUT = os.environ.get("K1_OUT", "save_k1")

CKPT = os.environ.get("K1_CKPT", os.path.join(K1_OUT, "e4_unified_ss.pt"))
W = int(os.environ.get("K1_WIDTH", "32")); D = int(os.environ.get("K1_DEPTH", "4"))

g = {}
run_cells([1, 7, 20], g); g["RUN_E4"] = False; run_cells([21, 23, 25], g)
torch = g["torch"]; np = g["np"]; device = g["device"]; DT = torch.get_default_dtype()
tt = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=device).to(DT)
compose_u = g["compose_u"]; Net = g["Net"]
G = {gg.fname: gg for gg in g["TRAIN_GEOMS"]}
refs = {"cube": g["cube0_at"], "cyl": lambda P: g["cyl0_at"](P, 0.5, 1.0), "sph": g["sph0_at"]}

net = Net(out_dim=4, width=W, depth=D, activation="adaptive", in_dim=8).to(device)
net.load_state_dict(torch.load(CKPT, map_location=device)); net.eval()
print("loaded", os.path.basename(CKPT), "| width=%d depth=%d params=%d" % (W, D, sum(p.numel() for p in net.parameters())))

def upinn(geom, P):
    with torch.no_grad(): return compose_u(net, tt(P), geom.wt)[0].cpu().numpy().ravel()
def relL2(a, b): return float(np.linalg.norm(a-b)/(np.linalg.norm(b)+1e-12))

for fn, ref in refs.items():
    geom = G[fn]
    C = geom.eval_cloud(15000, seed=777)
    t = np.random.default_rng(1).random(len(C))
    P = np.column_stack([C, t])
    up = upinn(geom, P); ur = np.asarray(ref(P)).ravel()
    w = geom.wnp(P)
    print("\n=== %s === rel_L2=%.4f" % (geom.name, relL2(up, ur)))
    # 1) scale against shape
    c = float(np.dot(up, ur)/np.dot(ur, ur))
    res_scaled = relL2(c*ur, up)  # error after the best-fit scale
    # shape error = min over c of ||up - c ur|| / ||ur||
    c2 = float(np.dot(up, ur)/np.dot(up, up)) if np.dot(up,up)>0 else 0
    err_after_scale = float(np.linalg.norm(up - c*ur)/ (np.linalg.norm(ur)+1e-12))
    bias = float(np.mean(up-ur))
    print("  scale c (up = c*ur)=%.4f | rel_L2 after best scale=%.4f | mean bias=%.2e | corr=%.4f"
          % (c, err_after_scale, bias, float(np.corrcoef(up, ur)[0,1])))
    # 2) by w bin (distance to the boundary)
    print("  by w (0 = boundary .. 1 = centre):")
    for lo, hi in [(0,.1),(.1,.3),(.3,.6),(.6,1.01)]:
        m = (w>=lo)&(w<hi)
        if m.sum()>50:
            print("    w[%.1f-%.1f] n=%5d relL2=%.4f  mean|u_ref|=%.4f  bias=%.2e"
                  % (lo,hi,m.sum(),relL2(up[m],ur[m]), np.mean(np.abs(ur[m])), np.mean(up[m]-ur[m])))
    # 3) by time
    print("  by time:", end=" ")
    for tlo,thi in [(0,.2),(.2,.5),(.5,.8),(.8,1.01)]:
        m=(P[:,3]>=tlo)&(P[:,3]<thi)
        if m.sum()>50: print("t[%.1f-%.1f]=%.3f"%(tlo,thi,relL2(up[m],ur[m])), end="  ")
    print()
