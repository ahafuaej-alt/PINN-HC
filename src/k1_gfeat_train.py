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

"""Global shape descriptors as input (volume V, <w>, V^(1/3)), so the network
can calibrate the amplitude per shape. No reference data; grad w as input."""
import os, sys, time, json
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
from _nbcells import run_cells
import numpy as np, torch

# Output directory: set K1_OUT to override (deposited copy has no
# absolute paths).
K1_OUT = os.environ.get("K1_OUT", "save_k1")

def E(k, d, cast=float):
    v = os.environ.get(k); return d if v is None else cast(v)

g = {}
run_cells([1], g); torch = g["torch"]; np = g["np"]; device = g["device"]
g["FD_H"] = float(os.environ.get("K1_FDH", "1e-4"))
run_cells([7, 20], g); g["RUN_E4"] = False; run_cells([21, 23, 25], g)
DT = torch.get_default_dtype()
tt = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=device).to(DT); g["tt"] = tt
Net = g["Net"]; residual_u = g["residual_u"]; eval_u = g["eval_u"]
TRAIN = g["TRAIN_GEOMS"]; ZS = g["ZS_GEOMS"]; ALLG = TRAIN + ZS

# --- global shape descriptors (constant per shape) ---
NG = 3
def gfeat_for(wnp):
    rng = np.random.default_rng(0); P = rng.random((300000, 4))
    ins = wnp(P) > 0; V = float(ins.mean()); wv = wnp(P)[ins]
    return np.array([V, float(wv.mean()), V**(1.0/3.0)], dtype=np.float64)
for gg in ALLG:
    gg.gf = gfeat_for(gg.wnp)
# standardized over the training shapes
GFM = np.mean([gg.gf for gg in TRAIN], 0); GFS = np.std([gg.gf for gg in TRAIN], 0) + 1e-9
for gg in ALLG:
    gg.wt.gfeat = tt(((gg.gf - GFM) / GFS).reshape(1, -1))
    print("  %-26s V=%.3f meanw=%.3f -> gfeat=%s" % (gg.name, gg.gf[0], gg.gf[1], np.round((gg.gf-GFM)/GFS,2)))

# --- compose_u with global features (in_dim = 8 + NG) ---
def compose_u(net, X, wt):
    w = wt(X); gw = wt.grad(X); gf = wt.gfeat.expand(X.shape[0], -1)
    raw = net(torch.cat([X, w, gw, gf], 1))
    return X[:, 3:4]*w*raw[:, 0:1], raw[:, 1:2], raw[:, 2:3], raw[:, 3:4]
g["compose_u"] = compose_u
for fn in ("residual_u", "eval_u"):
    g[fn].__globals__["compose_u"] = compose_u

W = int(E("K1_WIDTH", 128)); D = int(E("K1_DEPTH", 5)); NCOL = int(E("K1_NCOL", 3500))
ADAM = int(E("K1_ADAM", 3000)); LB_CHUNK = int(E("K1_LBFGS_CHUNK", 300)); LB_MAX = int(E("K1_LBFGS_MAXCHUNKS", 20))
PAT = int(E("K1_PATIENCE", 4)); LR = float(E("K1_LR", 1e-3))
ckpt = os.environ.get("K1_CKPT", os.path.join(K1_OUT, "e4_unified_gfeat.pt"))
IN_DIM = 8 + NG
print(">>> gfeat NG=%d in_dim=%d | width=%d depth=%d n_colloc=%d Adam=%d LBFGS %dx<=%d" % (NG, IN_DIM, W, D, NCOL, ADAM, LB_CHUNK, LB_MAX))

vals = []
for gg in TRAIN:
    C = gg.eval_cloud(6000, seed=321); P4 = np.column_stack([C, np.random.default_rng(9).random((len(C), 1))])
    vals.append((gg, tt(P4), gg.ref_at(P4)))
def held():
    ms = [eval_u(net, gg, X, U)["rel_l2"] for gg, X, U in vals]; return float(np.mean(ms)), ms
def sample(): return [gg.colloc(NCOL, 1.0) for gg in TRAIN]
def accum_backward(bs):
    tot = 0.0
    for gg, Xc in zip(TRAIN, bs):
        e1, e2, e3, e4 = residual_u(net, Xc, gg.wt, None)
        L = (e1**2).mean()+(e2**2).mean()+(e3**2).mean()+(e4**2).mean(); L.backward(); tot += float(L.detach())
    return tot

torch.manual_seed(42); np.random.seed(42)
net = Net(out_dim=4, width=W, depth=D, activation="adaptive", in_dim=IN_DIM).to(device)
t0 = time.time()
opt = torch.optim.Adam(net.parameters(), lr=LR); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ADAM)
bs = sample()
for it in range(ADAM):
    if it % 250 == 0: bs = sample()
    opt.zero_grad(); accum_backward(bs); opt.step(); sch.step()
    if it and it % 500 == 0:
        hv, ms = held(); print("  [Adam %4d] held=%.4f %s (%.0fc)" % (it, hv, " ".join("%s=%.4f"%(gg.fname,m) for gg,m in zip(TRAIN,ms)), time.time()-t0))
hv, ms = held(); print("  [Adam done] held=%.4f (%.0fc)" % (hv, time.time()-t0))

bs = sample()
opt2 = torch.optim.LBFGS(net.parameters(), max_iter=LB_CHUNK, history_size=100, line_search_fn="strong_wolfe", tolerance_grad=1e-16, tolerance_change=1e-16)
def clo(): opt2.zero_grad(); return torch.tensor(accum_backward(bs))
best = 1e9; bad = 0
for ci in range(LB_MAX):
    opt2.step(clo); hv, ms = held(); tag = ""
    if hv < best - 1e-4: best = hv; torch.save(net.state_dict(), ckpt); bad = 0; tag = " *"
    else: bad += 1
    print("  [LBFGS +%d] held=%.4f %s%s (%.0fc)" % (LB_CHUNK*(ci+1), hv, " ".join("%s=%.4f"%(gg.fname,m) for gg,m in zip(TRAIN,ms)), tag, time.time()-t0))
    if bad >= PAT: print("  plateau"); break
if os.path.exists(ckpt): net.load_state_dict(torch.load(ckpt, map_location=device))

# --- final metrics and scale diagnosis ---
print("\n--- final + scale ---")
res = {}
for gg in TRAIN:
    C = gg.eval_cloud(15000, seed=777); P4 = np.column_stack([C, np.random.default_rng(77).random((len(C),1))])
    with torch.no_grad(): up = compose_u(net, tt(P4), gg.wt)[0].cpu().numpy().ravel()
    ur = gg.ref_at(P4).ravel(); rel = float(np.linalg.norm(up-ur)/np.linalg.norm(ur))
    c = float(np.dot(up,ur)/np.dot(ur,ur)); aft = float(np.linalg.norm(up-c*ur)/np.linalg.norm(ur))
    res[gg.fname] = rel
    print("  %-10s rel_L2=%.4f  scale c=%.4f  after scaling=%.4f" % (gg.name, rel, c, aft))
print("mean rel_L2 = %.4f | time %.0f s" % (float(np.mean(list(res.values()))), time.time()-t0))
# zero-shot (quick check against analytics where available)
for gg in ZS:
    if gg.ref_at is None: continue
    C = gg.eval_cloud(6000, seed=777); P4 = np.column_stack([C, np.random.default_rng(7).random((len(C),1))])
    with torch.no_grad(): up = compose_u(net, tt(P4), gg.wt)[0].cpu().numpy().ravel()
    ur = gg.ref_at(P4).ravel()
    print("  ZS %-22s rel_L2=%.4f" % (gg.name, float(np.linalg.norm(up-ur)/np.linalg.norm(ur))))
print("checkpoint ->", ckpt)
