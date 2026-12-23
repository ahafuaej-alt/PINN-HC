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

"""Optuna search for the unified model with descriptors, on three shapes.

Short trials scored on held-out points; tunes width, depth, lr, fd_h and
n_colloc. Best result -> optuna_gfeat_best.json in K1_OUT.
"""
import os, sys, time, json
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
from _nbcells import run_cells
import numpy as np, torch, optuna

# Output directory: set K1_OUT to override (deposited copy has no
# absolute paths).
K1_OUT = os.environ.get("K1_OUT", "save_k1")

g = {}
run_cells([1], g); torch = g["torch"]; np = g["np"]; device = g["device"]
run_cells([7, 20], g); g["RUN_E4"] = False
DT = torch.get_default_dtype()
tt = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=device).to(DT); g["tt"] = tt
run_cells([21, 23, 25], g)   # cell 23 needs tt for gfeat, so define it first
Net = g["Net"]; residual_u = g["residual_u"]; eval_u = g["eval_u"]
# quick trials use three representatives: cube, cylinder R=0.5, sphere R=0.5
TRAIN = [gg for fn in ("cube","cyl5010","sph50") for gg in g["TRAIN_GEOMS"] if gg.fname==fn]

def gfeat_for(wnp):
    rng = np.random.default_rng(0); P = rng.random((200000, 4)); ins = wnp(P) > 0; V = float(ins.mean()); wv = wnp(P)[ins]
    return np.array([V, float(wv.mean()), V**(1./3.)])
for gg in TRAIN: gg.gf = gfeat_for(gg.wnp)
GFM = np.mean([gg.gf for gg in TRAIN], 0); GFS = np.std([gg.gf for gg in TRAIN], 0) + 1e-9
for gg in TRAIN: gg.wt.gfeat = tt(((gg.gf - GFM) / GFS).reshape(1, -1))
def compose_u(net, X, wt):
    w = wt(X); gw = wt.grad(X); gf = wt.gfeat.expand(X.shape[0], -1)
    raw = net(torch.cat([X, w, gw, gf], 1)); return X[:, 3:4]*w*raw[:, 0:1], raw[:, 1:2], raw[:, 2:3], raw[:, 3:4]
g["compose_u"] = compose_u
for fn in ("residual_u", "eval_u"): g[fn].__globals__["compose_u"] = compose_u

VALS = []
for gg in TRAIN:
    C = gg.eval_cloud(4000, seed=321); P4 = np.column_stack([C, np.random.default_rng(9).random((len(C),1))]); VALS.append((gg, tt(P4), gg.ref_at(P4)))
ADAM = int(os.environ.get("K1_ADAM", "800")); LBFGS = int(os.environ.get("K1_LBFGS", "1800")); N_TRIALS = int(os.environ.get("K1_TRIALS", "14"))

def objective(trial):
    W = trial.suggest_categorical("width", [96, 128, 160])
    D = trial.suggest_categorical("depth", [4, 5, 6])
    lr = trial.suggest_float("lr", 5e-4, 3e-3, log=True)
    fdh = trial.suggest_float("fd_h", 5e-5, 2e-4, log=True)
    ncol = trial.suggest_categorical("n_colloc", [2500, 4000])
    _EYE = torch.eye(4, device=device, dtype=DT) * fdh
    residual_u.__globals__["_EYE"] = _EYE; residual_u.__globals__["FD_H"] = fdh
    torch.manual_seed(0); np.random.seed(0)
    net = Net(out_dim=4, width=W, depth=D, activation="adaptive", in_dim=11).to(device)
    def sample(): return [gg.colloc(ncol, 1.0) for gg in TRAIN]
    def ab(bs):
        for gg, Xc in zip(TRAIN, bs):
            e1,e2,e3,e4 = residual_u(net, Xc, gg.wt, None); ((e1**2).mean()+(e2**2).mean()+(e3**2).mean()+(e4**2).mean()).backward()
    def held(): return float(np.mean([eval_u(net, gg, X, U)["rel_l2"] for gg, X, U in VALS]))
    t0 = time.time(); opt = torch.optim.Adam(net.parameters(), lr=lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ADAM)
    bs = sample()
    for it in range(ADAM):
        if it % 250 == 0: bs = sample()
        opt.zero_grad(); ab(bs); opt.step(); sch.step()
    bs = sample(); opt2 = torch.optim.LBFGS(net.parameters(), max_iter=LBFGS, history_size=100, line_search_fn="strong_wolfe", tolerance_grad=1e-16, tolerance_change=1e-16)
    def clo(): opt2.zero_grad(); ab(bs); return torch.tensor(0.0)
    try: opt2.step(clo)
    except Exception as e: print("  LBFGS err", repr(e)[:80])
    err = held()
    print("  trial %d: w=%d d=%d lr=%.1e fdh=%.1e ncol=%d -> held=%.4f (%.0fc)" % (trial.number, W, D, lr, fdh, ncol, err, time.time()-t0))
    return err

if __name__ == "__main__":
    print(">>> Optuna gfeat: %d trials, Adam=%d LBFGS=%d" % (N_TRIALS, ADAM, LBFGS))
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=1))
    study.optimize(objective, n_trials=N_TRIALS)
    print("\n=== best: held=%.4f ===" % study.best_value, study.best_params)
    json.dump({"best_value": study.best_value, "best_params": study.best_params,
               "all": [{"n": t.number, "val": t.value, "params": t.params} for t in study.trials]},
              open(os.path.join(K1_OUT, "optuna_gfeat_best.json"), "w"), indent=2)
    print("-> save_k1/optuna_gfeat_best.json")
