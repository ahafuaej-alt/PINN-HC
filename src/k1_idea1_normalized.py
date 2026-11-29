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

"""Dimensional ansatz, the alternative rejected in favour of the spectral one.

u = (q/a)*L^2*t*w*N with L = V^(1/3): the amplitude comes from dimensional
analysis and the network learns only the dimensionless shape N. Checked on the
family and on sizes outside the training range. K1_SHAPE=1 adds one
dimensionless shape descriptor; 0 is the plain normalization.
"""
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
run_cells([1], g); torch = g["torch"]; np = g["np"]; device = g["device"]; CTR = 0.5
Q = g["Q_SOURCE"]; A = g["A_COEFF"]
g["FD_H"] = float(os.environ.get("K1_FDH", "1e-4"))
run_cells([7, 20], g); g["RUN_E4"] = False
DT = torch.get_default_dtype()
tt = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=device).to(DT); g["tt"] = tt
run_cells([21, 23, 25], g)
Net = g["Net"]; residual_u = g["residual_u"]; eval_u = g["eval_u"]; GeomU = g["GeomU"]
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
    wt,wnp=make_w_cyl(R,H,0.0); return GeomU("cylinder R=%.2f"%R,"c%02d"%round(R*100),wt,wnp,lambda P: cyl0_at(P,R,H),make_bdry_cyl(R,H,0.0))
def gsph(R):
    wt,wnp=make_w_sph(R); return GeomU("sphere R=%.2f"%R,"s%02d"%round(R*100),wt,wnp,lambda P: sph0_at(P,R),bsph(R))

TRAIN=[gcube(),gcyl(0.5,1.0),gcyl(0.4,1.0),gcyl(0.3,1.0),gsph(0.5),gsph(0.42),gsph(0.35)]
# size transfer: below the trained minimum, plus an off-family ellipsoid
wt_ell,wnp_ell=g["make_w_ell"]((0.5,0.4,0.3))
G_ELL=GeomU("ellipsoid","ell",wt_ell,wnp_ell,None,g["make_bdry_ell"]((0.5,0.4,0.3)),has_analytic=False)
EXTRA=[gsph(0.30),gsph(0.25),gcyl(0.25,1.0),gcyl(0.20,1.0)]  # outside the trained size range

SHAPE=int(os.environ.get("K1_SHAPE","1"))  # 1: add the shape factor <w>; 0: plain normalization
# characteristic size L = V^(1/3) and, optionally, the descriptor <w>
def geom_props(wnp):
    rng=np.random.default_rng(0); P=rng.random((300000,4)); ins=wnp(P)>0; V=float(ins.mean()); mw=float(wnp(P)[ins].mean())
    return V**(1./3.), mw
for gg in TRAIN+EXTRA+[G_ELL]:
    L,mw=geom_props(gg.wnp); gg.Ls=L; gg.mw=mw
if SHAPE:
    MWM=np.mean([gg.mw for gg in TRAIN]); MWS=np.std([gg.mw for gg in TRAIN])+1e-9
    for gg in TRAIN+EXTRA+[G_ELL]: gg.wt.shape_feat=tt(np.array([[(gg.mw-MWM)/MWS]]))
for gg in TRAIN+EXTRA+[G_ELL]: gg.wt.Ls=gg.Ls

KQA=Q/A
def compose_u(net,X,wt):
    w=wt(X); gw=wt.grad(X)
    inp=[X,w,gw]
    if SHAPE: inp.append(wt.shape_feat.expand(X.shape[0],-1))
    raw=net(torch.cat(inp,1))
    u=KQA*(wt.Ls**2)*X[:,3:4]*w*raw[:,0:1]   # amplitude from dimensional analysis: (q/a)*L^2
    return u, raw[:,1:2], raw[:,2:3], raw[:,3:4]
g["compose_u"]=compose_u
for fn in ("residual_u","eval_u"): g[fn].__globals__["compose_u"]=compose_u
IN_DIM=8+(1 if SHAPE else 0)

W=int(E("K1_WIDTH",160)); D=int(E("K1_DEPTH",6)); NCOL=int(E("K1_NCOL",2500))
ADAM=int(E("K1_ADAM",2500)); LB_CHUNK=int(E("K1_LBFGS_CHUNK",300)); LB_MAX=int(E("K1_LBFGS_MAXCHUNKS",25)); PAT=int(E("K1_PATIENCE",5)); LR=float(E("K1_LR",1.6e-3))
ckpt=os.environ.get("K1_CKPT",os.path.join(K1_OUT, "e4_unified_norm.pt"))
print(">>> dimensional ansatz u=(q/a)L^2*t*w*N | shape_feat=%d in_dim=%d | width=%d depth=%d ncol=%d Adam=%d LBFGS %dx<=%d"%(SHAPE,IN_DIM,W,D,NCOL,ADAM,LB_CHUNK,LB_MAX))
print("  L=V^(1/3), (q/a)L^2 by shape:");
for gg in TRAIN: print("    %-12s L=%.3f (q/a)L²=%.3f"%(gg.name,gg.Ls,KQA*gg.Ls**2))

vals=[]
for gg in TRAIN:
    C=gg.eval_cloud(4000,seed=321); P4=np.column_stack([C,np.random.default_rng(9).random((len(C),1))]); vals.append((gg,tt(P4),gg.ref_at(P4)))
def held():
    ms=[eval_u(net,gg,X,U)["rel_l2"] for gg,X,U in vals]; return float(np.mean(ms)),ms
def sample(): return [gg.colloc(NCOL,1.0) for gg in TRAIN]
def accum_backward(bs):
    tot=0.0
    for gg,Xc in zip(TRAIN,bs):
        e1,e2,e3,e4=residual_u(net,Xc,gg.wt,None); L=(e1**2).mean()+(e2**2).mean()+(e3**2).mean()+(e4**2).mean(); L.backward(); tot+=float(L.detach())
    return tot

torch.manual_seed(42); np.random.seed(42)
net=Net(out_dim=4,width=W,depth=D,activation="adaptive",in_dim=IN_DIM).to(device)
t0=time.time()
opt=torch.optim.Adam(net.parameters(),lr=LR); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=ADAM)
bs=sample()
for it in range(ADAM):
    if it%250==0: bs=sample()
    opt.zero_grad(); accum_backward(bs); opt.step(); sch.step()
    if it and it%500==0: hv,ms=held(); print("  [Adam %4d] held=%.4f (%.0fc)"%(it,hv,time.time()-t0))
hv,ms=held(); print("  [Adam done] held=%.4f (%.0fc)"%(hv,time.time()-t0))
bs=sample()
opt2=torch.optim.LBFGS(net.parameters(),max_iter=LB_CHUNK,history_size=100,line_search_fn="strong_wolfe",tolerance_grad=1e-16,tolerance_change=1e-16)
def clo(): opt2.zero_grad(); return torch.tensor(accum_backward(bs))
best=1e9; bad=0
for ci in range(LB_MAX):
    opt2.step(clo); hv,ms=held(); tag=""
    if hv<best-1e-4: best=hv; torch.save(net.state_dict(),ckpt); bad=0; tag=" *"
    else: bad+=1
    print("  [LBFGS +%d] held=%.4f%s (%.0fc)"%(LB_CHUNK*(ci+1),hv,tag,time.time()-t0))
    if bad>=PAT: print("  plateau"); break
if os.path.exists(ckpt): net.load_state_dict(torch.load(ckpt,map_location=device))

def rel(gg,n=15000,seed=777):
    C=gg.eval_cloud(n,seed=seed); P4=np.column_stack([C,np.random.default_rng(77).random((len(C),1))])
    with torch.no_grad(): up=compose_u(net,tt(P4),gg.wt)[0].cpu().numpy().ravel()
    ur=gg.ref_at(P4).ravel(); return float(np.linalg.norm(up-ur)/np.linalg.norm(ur))
print("\n--- training shapes ---")
tr=[rel(gg) for gg in TRAIN]
for gg,e in zip(TRAIN,tr): print("  %-12s rel_L2=%.4f"%(gg.name,e))
print("  mean=%.4f"%np.mean(tr))
print("--- size transfer (outside the training range) ---")
for gg in EXTRA: print("  %-12s (L=%.3f) rel_L2=%.4f"%(gg.name,gg.Ls,rel(gg,8000)))
print("checkpoint ->",ckpt)
