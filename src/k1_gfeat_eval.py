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

"""Zero-shot check of the rich model on intermediate sizes of the same family."""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
from _nbcells import run_cells
import numpy as np, torch

# Output directory: set K1_OUT to override (deposited copy has no
# absolute paths).
K1_OUT = os.environ.get("K1_OUT", "save_k1")

g = {}
run_cells([1], g); torch = g["torch"]; np = g["np"]; device = g["device"]; CTR = 0.5
g["FD_H"] = 1e-4
run_cells([7, 20], g); g["RUN_E4"] = False; run_cells([21, 23, 25], g)
DT = torch.get_default_dtype()
tt = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=device).to(DT)
Net = g["Net"]; GeomU = g["GeomU"]
cube0_at, cyl0_at, sph0_at = g["cube0_at"], g["cyl0_at"], g["sph0_at"]
make_w_cyl = g["make_w_cyl"]; w_cube_t = g["w_cube_t"]; w_cube_np = g["w_cube_np"]
bdry_cube_np = g["bdry_cube_np"]; make_bdry_cyl = g["make_bdry_cyl"]

def make_w_sph(R=0.5):
    def wt(X):
        rr2=(X[:,0:1]-CTR)**2+(X[:,1:2]-CTR)**2+(X[:,2:3]-CTR)**2; return 1.0-rr2/R**2
    def wgt(X): return torch.cat([-2*(X[:,0:1]-CTR)/R**2,-2*(X[:,1:2]-CTR)/R**2,-2*(X[:,2:3]-CTR)/R**2],1)
    wt.grad=wgt
    def wnp(P):
        rr2=(P[:,0]-CTR)**2+(P[:,1]-CTR)**2+(P[:,2]-CTR)**2; return 1.0-rr2/R**2
    return wt,wnp
def bsph(R):
    def b(n):
        d=np.random.randn(n,3); d/=np.linalg.norm(d,axis=1,keepdims=True); return np.array([CTR,CTR,CTR])+R*d
    return b
def gcube(): return GeomU("cube","cube",w_cube_t,w_cube_np,cube0_at,bdry_cube_np)
def gcyl(R,H):
    wt,wnp=make_w_cyl(R,H,0.0); return GeomU("cylinder R=%.2f"%R,"c",wt,wnp,lambda P: cyl0_at(P,R,H),make_bdry_cyl(R,H,0.0))
def gsph(R):
    wt,wnp=make_w_sph(R); return GeomU("sphere R=%.2f"%R,"s",wt,wnp,lambda P: sph0_at(P,R),bsph(R))

# the training shapes, needed to standardize gfeat as in training
TRAIN=[gcube(),gcyl(0.5,1.0),gcyl(0.4,1.0),gcyl(0.3,1.0),gsph(0.5),gsph(0.42),gsph(0.35)]
def gfeat_for(wnp):
    rng=np.random.default_rng(0); P=rng.random((300000,4)); ins=wnp(P)>0; V=float(ins.mean()); wv=wnp(P)[ins]
    return np.array([V,float(wv.mean()),V**(1./3.)])
for gg in TRAIN: gg.gf=gfeat_for(gg.wnp)
GFM=np.mean([gg.gf for gg in TRAIN],0); GFS=np.std([gg.gf for gg in TRAIN],0)+1e-9
def set_gfeat(gg): gg.wt.gfeat=tt(((gfeat_for(gg.wnp)-GFM)/GFS).reshape(1,-1))

def compose_u(net,X,wt):
    w=wt(X); gw=wt.grad(X); gf=wt.gfeat.expand(X.shape[0],-1)
    raw=net(torch.cat([X,w,gw,gf],1)); return X[:,3:4]*w*raw[:,0:1],None,None,None

net=Net(out_dim=4,width=128,depth=5,activation="adaptive",in_dim=11).to(device)
net.load_state_dict(torch.load(os.path.join(K1_OUT, "e4_unified_rich.pt"),map_location=device)); net.eval()

print("=== zero-shot on intermediate sizes of the family (interpolation) ===")
for gg in [gcyl(0.45,1.0), gcyl(0.35,1.0), gsph(0.46), gsph(0.38)]:
    set_gfeat(gg)
    C=gg.eval_cloud(10000,seed=777); P4=np.column_stack([C,np.random.default_rng(7).random((len(C),1))])
    with torch.no_grad(): up=compose_u(net,tt(P4),gg.wt)[0].cpu().numpy().ravel()
    ur=gg.ref_at(P4).ravel()
    print("  %-12s V=%.3f  rel_L2=%.4f"%(gg.name, gg.gf[0] if hasattr(gg,'gf') else gfeat_for(gg.wnp)[0], float(np.linalg.norm(up-ur)/np.linalg.norm(ur))))
