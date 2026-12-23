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

"""All experiments of the paper in one file.

Belkin, Alhaj Hasan, Koroleva, "Scaling PINN for Transient Heat Conduction" (historical working title; see CITATION.cff for the final manuscript title).

Assembled from pinn3d_k1_experiments.ipynb and src/k1_idea2_spectral.py, which
is not part of the notebook although it gives the 0.19% result. The code is
verbatim; comments and figure labels were translated from Russian, and the
three structural edits are marked "[merged]" where they occur. The notebook
keeps the original wording and its markdown narrative.

    python pinn3d_k1_all.py              # everything, hours on a GTX 1060
    K1_SMOKE=1 python pinn3d_k1_all.py   # token budgets, minutes, NOT the
                                         # numbers of the paper

Output goes to $K1_OUT (default ./save_k1); no absolute paths. Sections are
selected by the RUN_E* flags below or by environment variables of the same
name. Result-to-script map: MAPPING.md. Versions: requirements.txt.
"""
# ---------------------------------------------------------------------------
# Section 0. Environment
# ---------------------------------------------------------------------------
import os as _os

SAVE_DIR = _os.environ.get("K1_OUT", "save_k1")
K1_SMOKE = _os.environ.get("K1_SMOKE", "0") not in ("0", "", "false", "False")


def _flag(name, default):
    """Run flag: environment variable wins over the literal default."""
    v = _os.environ.get(name)
    if v is None:
        return default
    return v not in ("0", "", "false", "False")


# --------------------------------------------------------------------------
# Run configuration: physics constants, flags, base training config
# --------------------------------------------------------------------------

import os, json, math, time, copy
import numpy as np
import torch
torch.set_default_dtype(torch.float64)
SEED = 42
def seed_all(s=SEED):
    torch.manual_seed(s); np.random.seed(s)
seed_all()
A_COEFF, Q_SOURCE, PI = 0.5, 1.0, math.pi
FD_H = 1e-4
_os.makedirs(SAVE_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

# ---------------- RUN FLAGS ----------------
RUN_E1 = _flag("RUN_E1", True)                 # anchor-free, full size (~60-90 min)
RUN_E2 = _flag("RUN_E2", True)                 # 5 seeds x 2 modes, base size (~2-3 h)
RUN_E3 = _flag("RUN_E3", True)                 # baseline vs methodology (~30-40 min)
RUN_E4 = _flag("RUN_E4", True)                 # unified SDF model + zero-shot (~60-90 min)
RUN_E4_SPECIALISTS = _flag("RUN_E4_SPECIALISTS", False)    # per-shape specialists; redundant for the
                              # 7-shape family, the unified model is <1% on each
FORCE_RETRAIN = _flag("FORCE_RETRAIN", False)         # True = ignore checkpoints and retrain
N_SEEDS = 5                   # seeds in E2; 3 is enough
COLAB_BUDGET = _flag("COLAB_BUDGET", False)          # Colab (T4/A100 16GB+): full sizes, 30k points
FULL_WIDTH, FULL_DEPTH = 256, 5
# collocation points per step: 8000 on a 3 GB GTX 1060; lower it (6000/4000)
# on CUDA out of memory, or set COLAB_BUDGET=True for the 30k of the paper.
FULL_N_COLLOC = 30000 if COLAB_BUDGET else 8000
USE_ANCHOR_UNIFIED = _flag("USE_ANCHOR_UNIFIED", False)    # False: physics only. Conditioned on
                              # geometry the unified model is <1% without anchors.

# base training config
def base_cfg(**kw):
    c = dict(bc_ic="hard",          # soft | hard
             weights="balanced",    # balanced | equal
             time_marching=False, causal=False, relative_anchor=False,
             activation="adaptive", # adaptive | tanh | plain
             lbfgs=True, width=128, depth=4,
             adam_iters=4000, lbfgs_iters=1500, lr=1e-3,
             n_colloc=8000, n_bc=4000, n_ic=4000, n_anchor=8000,
             windows=[0.1,0.2,0.3,0.4,0.5,0.7,0.8,0.9,1.0], adam_per_window=1200,
             rel_eps=0.1, causal_eps=2.0, eval_every=500, use_anchor=True)
    c.update(kw); return c

# --- [merged] smoke-test budget -------------------------------------------
# K1_SMOKE=1 shrinks every budget so that the whole pipeline can be executed
# in minutes on a CPU. It does not reproduce the numbers of the paper.
if K1_SMOKE:
    FULL_WIDTH, FULL_DEPTH = 16, 2
    FULL_N_COLLOC = 256
    N_SEEDS = 1
    _base_cfg_full = base_cfg

    def base_cfg(**kw):
        c = _base_cfg_full()
        c.update(kw)
        # forced last, so that a caller's full-size arguments cannot undo it
        c.update(dict(width=16, depth=2, adam_iters=20, lbfgs_iters=5,
                      n_colloc=256, n_bc=128, n_ic=128, n_anchor=256,
                      windows=[0.5, 1.0], adam_per_window=10, eval_every=10))
        return c
    print("[K1_SMOKE] token budgets in use - results are NOT the paper's.")


# --------------------------------------------------------------------------
# Section 1. Cube reference solutions (exact series + FDM)
# --------------------------------------------------------------------------

def analytic(x,y,z,t,a=A_COEFF,q=Q_SOURCE,N=41,chunk=256):
    # [merged] summed over chunks of points: one pass over the 54,043-point
    # reference grid needed 3.7 GB; the sum is unchanged term by term
    x,y,z,t=(np.asarray(v,dtype=np.float64) for v in (x,y,z,t))
    odd=np.arange(1,N+1,2); n,m,p=np.meshgrid(odd,odd,odd,indexing="ij")
    n,m,p=n.ravel(),m.ravel(),p.ravel()
    lam=a*PI**2*(n**2+m**2+p**2); amp=64.0*q/(a*PI**5*n*m*p*(n**2+m**2+p**2))
    u=np.empty(x.shape[0])
    for s in range(0,x.shape[0],chunk):
        e=s+chunk
        tr=1.0-np.exp(-lam[None,:]*t[s:e,None])
        sp=(np.sin(n[None,:]*PI*x[s:e,None])*np.sin(m[None,:]*PI*y[s:e,None])*np.sin(p[None,:]*PI*z[s:e,None]))
        u[s:e]=np.sum(amp[None,:]*tr*sp,axis=1)
    u+=np.exp(-a*3*PI**2*t)*np.sin(PI*x)*np.sin(PI*y)*np.sin(PI*z)
    return u
def analytic_at(P): return analytic(P[:,0],P[:,1],P[:,2],P[:,3]).reshape(-1,1)

def fdm_solve(Nspace=32, t_end=1.0, a=A_COEFF, q=Q_SOURCE, safety=0.4, save_t=(0.1,0.25,0.5,1.0)):
    h=1.0/Nspace
    dt=safety*h*h/(6*a)
    nsteps=int(math.ceil(t_end/dt)); dt=t_end/nsteps
    g=np.linspace(0,1,Nspace+1)
    X,Y,Z=np.meshgrid(g,g,g,indexing="ij")
    u=(np.sin(PI*X)*np.sin(PI*Y)*np.sin(PI*Z))
    u[0,:,:]=u[-1,:,:]=u[:,0,:]=u[:,-1,:]=u[:,:,0]=u[:,:,-1]=0.0
    snaps={0.0:u.copy()}; got=set()
    c=a*dt/(h*h)
    for s in range(1,nsteps+1):
        lap=(-6*u); lap[1:-1,1:-1,1:-1]=(u[2:,1:-1,1:-1]+u[:-2,1:-1,1:-1]
             +u[1:-1,2:,1:-1]+u[1:-1,:-2,1:-1]+u[1:-1,1:-1,2:]+u[1:-1,1:-1,:-2]-6*u[1:-1,1:-1,1:-1])
        un=u+c*lap+dt*q
        un[0,:,:]=un[-1,:,:]=un[:,0,:]=un[:,-1,:]=un[:,:,0]=un[:,:,-1]=0.0
        u=un; tcur=s*dt
        for ts in save_t:
            if ts not in got and abs(tcur-ts)<=dt/2: snaps[ts]=u.copy(); got.add(ts)
    return g, snaps


# --------------------------------------------------------------------------
# Section 2. Cube sampling (Sobol, held-out set, anchor points)
# --------------------------------------------------------------------------

def sobol(n,seed): return torch.quasirandom.SobolEngine(4,scramble=True,seed=seed).draw(n).cpu().numpy().astype(np.float64)
def tt(a): return torch.tensor(a,device=device)
def colloc(n,t_max=1.0,early=0.5):
    X=torch.rand(n,4,device=device); k=int(n*early)
    if k>0: X[:k,3]=X[:k,3]**2
    X[:,3]*=t_max; return X
def colloc_plain(n,t_max=1.0):   # vanilla baseline: uniform, no clustering
    X=torch.rand(n,4,device=device); X[:,3]*=t_max; return X
def bdry(n,t_max=1.0):
    X=torch.rand(n,4,device=device); X[:,3]*=t_max
    f=torch.randint(0,3,(n,),device=device); s=torch.randint(0,2,(n,),device=device).double()
    X[torch.arange(n,device=device),f]=s; return X
def initial(n):
    X=torch.rand(n,4,device=device); X[:,3]=0.0
    u0=torch.sin(PI*X[:,0:1])*torch.sin(PI*X[:,1:2])*torch.sin(PI*X[:,2:3]); return X,u0
# Held-out sets and the cube reference grid. The triple series (GRID, ~3.7 GB
# RAM) is needed only by E1-E3, so it is skipped when they are off.
if RUN_E1 or RUN_E2 or RUN_E3:
    VAL_P=sobol(512 if K1_SMOKE else 6000,777); Xv=tt(VAL_P); VU=analytic_at(VAL_P)
    TEST_P=sobol(1024 if K1_SMOKE else 20000,999); Xt=tt(TEST_P); TU=analytic_at(TEST_P)
    gx=np.linspace(0,1,7 if K1_SMOKE else 17); gt_=np.linspace(0,1,11)
    GX,GY,GZ,GT=np.meshgrid(gx,gx,gx,gt_,indexing="ij")
    GRID_P=np.column_stack([GX.ravel(),GY.ravel(),GZ.ravel(),GT.ravel()]); Xg=tt(GRID_P); GU=analytic_at(GRID_P)
    ANCH_P=sobol(512 if K1_SMOKE else 8000,111); Xa=tt(ANCH_P); Ua=tt(analytic_at(ANCH_P))
    print("held-out:", TEST_P.shape, "| якоря:", ANCH_P.shape)
else:
    print("E1-E3 выключены — тяжёлые эталоны куба (VAL/TEST/GRID/ANCH) не строятся")


# --------------------------------------------------------------------------
# Section 3. Network, solution composite, residuals (mixed form by finite differences; autodiff for the baseline)
# --------------------------------------------------------------------------

F=torch.nn.functional
class Net(torch.nn.Module):
    '''1-й слой sin, скрытые — обучаемая смесь (adaptive), tanh или plain (tanh везде, без sin).
       in_dim=5 для единой SDF-модели (вход x,y,z,t,w).'''
    def __init__(self,out_dim=4,width=128,depth=4,activation="adaptive",in_dim=4):
        super().__init__(); self.act=activation
        L=torch.nn.Linear
        self.lin=torch.nn.ModuleList([L(in_dim,width)]+[L(width,width) for _ in range(depth)]+[L(width,out_dim)])
        self.NACT=9
        self.w=torch.nn.Parameter(torch.zeros(depth,self.NACT))
        for m in self.modules():
            if isinstance(m,torch.nn.Linear): torch.nn.init.xavier_normal_(m.weight); torch.nn.init.zeros_(m.bias)
    def mix(self,z,k):
        # trainable mixture of 9 activations, softmax weights per layer
        a=torch.softmax(self.w[k],0)
        return (a[0]*torch.sin(z)+a[1]*torch.cos(z)+a[2]*torch.tanh(z)+a[3]*torch.sigmoid(z)
                +a[4]*F.gelu(z)+a[5]*F.silu(z)+a[6]*F.mish(z)+a[7]*F.softplus(z)+a[8]*F.elu(z))
    def forward(self,X):
        if self.act=="plain":
            H=torch.tanh(self.lin[0](X))
            for l in self.lin[1:-1]: H=torch.tanh(l(H))
            return self.lin[-1](H)
        H=torch.sin(self.lin[0](X))
        for k,l in enumerate(self.lin[1:-1]):
            H=self.mix(l(H),k) if self.act=="adaptive" else torch.tanh(l(H))
        return self.lin[-1](H)

def u0_field(X): return torch.sin(PI*X[:,0:1])*torch.sin(PI*X[:,1:2])*torch.sin(PI*X[:,2:3])
def S_field(X): return 64.0*X[:,0:1]*(1-X[:,0:1])*X[:,1:2]*(1-X[:,1:2])*X[:,2:3]*(1-X[:,2:3])

def compose(cfg,netP,netN,X):
    raw=netN(X)
    if cfg["bc_ic"]=="soft":   u=raw[:,0:1]
    elif cfg["bc_ic"]=="hard": u=u0_field(X)+X[:,3:4]*S_field(X)*raw[:,0:1]
    else: raise ValueError("bc_ic: soft|hard")
    return u, raw[:,1:2], raw[:,2:3], raw[:,3:4]

_EYE=torch.eye(4,device=device)*FD_H
def mim_residual_fd(cfg,netP,netN,X):
    N=X.shape[0]; parts=[X]
    for d in range(4): parts.append(X+_EYE[d]); parts.append(X-_EYE[d])
    Xb=torch.cat(parts,0)
    u_b,px_b,py_b,pz_b=compose(cfg,netP,netN,Xb)
    def bl(a,i): return a[i*N:(i+1)*N]
    inv=1.0/(2*FD_H)
    u_x=(bl(u_b,1)-bl(u_b,2))*inv; u_y=(bl(u_b,3)-bl(u_b,4))*inv
    u_z=(bl(u_b,5)-bl(u_b,6))*inv; u_t=(bl(u_b,7)-bl(u_b,8))*inv
    pxx=(bl(px_b,1)-bl(px_b,2))*inv; pyy=(bl(py_b,3)-bl(py_b,4))*inv; pzz=(bl(pz_b,5)-bl(pz_b,6))*inv
    px,py,pz=bl(px_b,0),bl(py_b,0),bl(pz_b,0)
    e1,e2,e3=px-u_x,py-u_y,pz-u_z
    e4=u_t-A_COEFF*(pxx+pyy+pzz)-Q_SOURCE
    if cfg["causal"]:
        t=X[:,3].detach(); r2=(e4.detach()**2).squeeze(-1); o=torch.argsort(t)
        cum=torch.zeros_like(r2); cum[o]=torch.cumsum(r2[o],0)-r2[o]
        e4=e4*torch.sqrt(torch.exp(-cfg["causal_eps"]*cum)+1e-12).unsqueeze(-1)
    return e1,e2,e3,e4

def ad_residual_plain(net,X):
    '''Классическая невязка автодифом 2-го порядка для ванильного бэйзлайна (сеть с одним выходом u).'''
    X=X.clone().requires_grad_(True)
    u=net(X)[:,0:1]
    g=torch.autograd.grad(u,X,torch.ones_like(u),create_graph=True)[0]
    uxx=torch.autograd.grad(g[:,0:1],X,torch.ones_like(u),create_graph=True)[0][:,0:1]
    uyy=torch.autograd.grad(g[:,1:2],X,torch.ones_like(u),create_graph=True)[0][:,1:2]
    uzz=torch.autograd.grad(g[:,2:3],X,torch.ones_like(u),create_graph=True)[0][:,2:3]
    return g[:,3:4]-A_COEFF*(uxx+uyy+uzz)-Q_SOURCE


# --------------------------------------------------------------------------
# Section 4. Training loop train(cfg), evaluation, error-vs-time curve
# --------------------------------------------------------------------------

@torch.no_grad()
def evaluate(netP,netN,cfg,X,U_np):
    u=compose(cfg,netP,netN,X)[0].cpu().numpy().reshape(-1); ut=np.asarray(U_np).reshape(-1)
    rel=float(np.linalg.norm(u-ut)/(np.linalg.norm(ut)+1e-12))
    return dict(rel_l2=rel, r2=float(1-np.sum((u-ut)**2)/(np.sum((ut-ut.mean())**2)+1e-12)),
                rmse=float(np.sqrt(np.mean((u-ut)**2))), max_err=float(np.max(np.abs(u-ut))))

def loss_weights(cfg):
    return [1,1,1,1,10,10,50] if cfg["weights"]=="balanced" else [1,1,1,1,1,1,1]

def total_loss(cfg,netP,netN,Xc,Xbc,Xic,uic,Xanc,Uanc):
    w=loss_weights(cfg)
    e1,e2,e3,e4=mim_residual_fd(cfg,netP,netN,Xc)
    Lp=w[0]*(e1**2).mean()+w[1]*(e2**2).mean()+w[2]*(e3**2).mean()+w[3]*(e4**2).mean()
    if cfg["bc_ic"]=="soft":
        Lp=Lp+w[4]*(compose(cfg,netP,netN,Xbc)[0]**2).mean()
        Lp=Lp+w[5]*((compose(cfg,netP,netN,Xic)[0]-uic)**2).mean()
    if cfg["use_anchor"]:
        a_err=compose(cfg,netP,netN,Xanc)[0]-Uanc
        if cfg["relative_anchor"]: a_err=a_err/(Uanc.abs()+cfg["rel_eps"])
        Lp=Lp+w[6]*(a_err**2).mean()
    return Lp

def per_time_grid(netN,cfg):
    return [[float(v),evaluate(None,netN,cfg,Xg[GRID_P[:,3]==v],GU[GRID_P[:,3]==v])["rel_l2"]]
            for v in np.unique(GRID_P[:,3])]

def train(cfg, verbose=False):
    assert cfg["bc_ic"] in ("soft","hard")
    netP=None
    netN=Net(out_dim=4,width=cfg["width"],depth=cfg["depth"],activation=cfg["activation"]).to(device)
    hist={"it":[],"val":[]}
    def track(step,t_max=1.0):
        sel=VAL_P[:,3]<=t_max
        Xs=Xv if t_max>=0.999 else Xv[torch.as_tensor(sel,device=device)]
        Us=VU if t_max>=0.999 else VU[sel]
        hist["it"].append(step); hist["val"].append(evaluate(netP,netN,cfg,Xs,Us)["rel_l2"])
    opt=torch.optim.Adam(netN.parameters(),lr=cfg["lr"]); g=0; t0=time.time()
    def sample(t_max): return colloc(cfg["n_colloc"],t_max),bdry(cfg["n_bc"],t_max),initial(cfg["n_ic"])
    if cfg["time_marching"]:
        for tm in cfg["windows"]:
            for gr in opt.param_groups: gr["lr"]=cfg["lr"]
            sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg["adam_per_window"])
            mask=(Xa[:,3]<=tm); Xaw,Uaw=Xa[mask],Ua[mask]
            Xc,Xbc,(Xic,uic)=sample(tm)
            for it in range(cfg["adam_per_window"]):
                if it%500==0: Xc,Xbc,(Xic,uic)=sample(tm)
                opt.zero_grad(); total_loss(cfg,netP,netN,Xc,Xbc,Xic,uic,Xaw,Uaw).backward()
                opt.step(); sch.step(); g+=1
                if g%cfg["eval_every"]==0: track(g,tm)
            if verbose: print("  окно t<=%.2f: val L2=%.4f (%.0f c)"%(tm,hist["val"][-1] if hist["val"] else float('nan'),time.time()-t0))
    else:
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg["adam_iters"])
        Xc,Xbc,(Xic,uic)=sample(1.0)
        for it in range(cfg["adam_iters"]):
            if it%500==0: Xc,Xbc,(Xic,uic)=sample(1.0)
            opt.zero_grad(); total_loss(cfg,netP,netN,Xc,Xbc,Xic,uic,Xa,Ua).backward()
            opt.step(); sch.step(); g+=1
            if g%cfg["eval_every"]==0: track(g)
    if cfg["lbfgs"]:
        Xc,Xbc,(Xic,uic)=sample(1.0)
        opt2=torch.optim.LBFGS(netN.parameters(),max_iter=cfg["lbfgs_iters"],history_size=50,
                               line_search_fn="strong_wolfe",tolerance_grad=1e-14,tolerance_change=1e-14)
        def clo():
            opt2.zero_grad(); L=total_loss(cfg,netP,netN,Xc,Xbc,Xic,uic,Xa,Ua); L.backward(); return L
        opt2.step(clo); track(g+cfg["lbfgs_iters"])
    m=evaluate(netP,netN,cfg,Xt,TU)
    m["time"]=time.time()-t0
    return dict(netP=netP,netN=netN,cfg=cfg,hist=hist,metrics=m,per_time=per_time_grid(netN,cfg))


# --------------------------------------------------------------------------
# Section 5. Plotting utilities
# --------------------------------------------------------------------------

import matplotlib; matplotlib.rcParams.update({"figure.dpi":120}); import matplotlib.pyplot as plt
def plot_pertime(pairs, title, fname):
    plt.figure(figsize=(6.6,3.6))
    marks=["o-","s--","^:","d-.","v-"]
    for (lbl,per),mk in zip(pairs,marks):
        plt.plot([r[0] for r in per],[r[1]*100 for r in per],mk,label=lbl)
    plt.xlabel("t"); plt.ylabel("relative L2, %"); plt.title(title); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{SAVE_DIR}/{fname}"); plt.show()

def plot_pertime_dual(times,err_fdm,err_an,title,fname):
    plt.figure(figsize=(6.6,3.6))
    plt.plot(times,[e*100 for e in err_fdm],"s--",label="PINN vs FDM")
    if err_an is not None:
        plt.plot(times,[e*100 for e in err_an],"o-",label="PINN vs analytical")
    plt.xlabel("t"); plt.ylabel("relative L2, %"); plt.title(title); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{SAVE_DIR}/{fname}"); plt.show()

def fields5(up,ua,uf,extent,title,fname,coord=("x","y")):
    '''ua=None -> 3 панели (PINN | МКР | diff), иначе 5 панелей.'''
    if ua is None:
        d_fm=np.abs(up-uf)
        panels=[(up,"PINN","viridis",np.nanmax(up)),(uf,"FDM","viridis",np.nanmax(uf)),
                (d_fm,"|PINN-FDM|","magma",np.nanmax(d_fm))]
        fig,ax=plt.subplots(1,3,figsize=(10.5,3.4))
    else:
        d_fm=np.abs(up-uf); d_an=np.abs(up-ua)
        vmax=np.nanmax([np.nanmax(up),np.nanmax(ua),np.nanmax(uf)])
        panels=[(up,"PINN","viridis",vmax),(ua,"analytical","viridis",vmax),(uf,"FDM","viridis",vmax),
                (d_fm,"|PINN-FDM|","magma",np.nanmax(d_fm)),(d_an,"|PINN-analytical|","magma",np.nanmax(d_an))]
        fig,ax=plt.subplots(1,5,figsize=(17,3.4))
    for a_,(d,ttl,cm,vmx) in zip(np.atleast_1d(ax),panels):
        im=a_.imshow(d.T,origin="lower",extent=extent,cmap=cm,vmin=0,vmax=vmx,aspect="auto")
        a_.set_title(ttl); a_.set_xlabel(coord[0]); a_.set_ylabel(coord[1]); fig.colorbar(im,ax=a_,fraction=0.046)
    fig.suptitle(title); plt.tight_layout(); plt.savefig(f"{SAVE_DIR}/{fname}"); plt.show()

def scatter3d(Xin,title,fname,Xbd=None,s=4):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    fig=plt.figure(figsize=(5.0,4.6)); ax=fig.add_subplot(111,projection="3d")
    ax.scatter(Xin[:,0],Xin[:,1],Xin[:,2],c="#1f77b4",s=s,alpha=0.35,label="interior")
    if Xbd is not None: ax.scatter(Xbd[:,0],Xbd[:,1],Xbd[:,2],c="#d9534f",s=s,alpha=0.55,label="boundary")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z"); ax.set_title(title)
    if Xbd is not None: ax.legend(loc="upper right",fontsize=8)
    plt.tight_layout(); plt.savefig(f"{SAVE_DIR}/{fname}"); plt.show()


# --------------------------------------------------------------------------
# Experiment E1. Anchor-free solver (no reference points)
# --------------------------------------------------------------------------

if RUN_E1:
    cfg_e1=base_cfg(bc_ic="hard",time_marching=True,causal=True,relative_anchor=False,
                    use_anchor=False,activation="adaptive",width=FULL_WIDTH,depth=FULL_DEPTH,
                    adam_per_window=2000,lbfgs_iters=6000,n_colloc=FULL_N_COLLOC,
                    windows=[0.1,0.2,0.3,0.4,0.5,0.7,0.8,0.9,1.0])
    ck=f"{SAVE_DIR}/e1_anchorfree.pt"
    if os.path.exists(ck) and not FORCE_RETRAIN:
        netE1=Net(out_dim=4,width=FULL_WIDTH,depth=FULL_DEPTH,activation="adaptive").to(device)
        netE1.load_state_dict(torch.load(ck,map_location=device)); netE1.eval()
        m_e1=evaluate(None,netE1,cfg_e1,Xt,TU); m_e1["time"]=float("nan")
        per_e1=per_time_grid(netE1,cfg_e1)
        print("E1: загружен чекпойнт", ck)
    else:
        seed_all(SEED)
        r=train(cfg_e1,verbose=True)
        netE1=r["netN"]; m_e1=r["metrics"]; per_e1=r["per_time"]
        torch.save(netE1.state_dict(),ck)
    print("E1 ANCHOR-FREE (куб, полный размер): L2=%.4f  R2=%.6f  RMSE=%.2e  max=%.2e"%(
          m_e1["rel_l2"],m_e1["r2"],m_e1["rmse"],m_e1["max_err"]))

    pairs=[("Без опорных точек (anchor-free)",per_e1)]
    m_anch=None; per_anch=None
    _cands=["model_final.pt", f"{SAVE_DIR}/model_final.pt"]
    MP=next((p for p in _cands if os.path.exists(p)),None)
    if MP is not None:
        sd=torch.load(MP,map_location=device)
        nlin=sum(1 for k in sd if k.startswith("lin.") and k.endswith(".weight"))
        W=sd["lin.0.weight"].shape[0]; D=nlin-2
        netA=Net(out_dim=sd["lin.%d.weight"%(nlin-1)].shape[0],width=W,depth=D,activation="adaptive").to(device)
        netA.load_state_dict(sd); netA.eval()
        cfgA=base_cfg(bc_ic="hard",width=W,depth=D)
        m_anch=evaluate(None,netA,cfgA,Xt,TU); per_anch=per_time_grid(netA,cfgA)
        pairs.append(("С опорными точками (из статьи)",per_anch))
        print("Для сравнения (с якорями, model_final.pt): L2=%.4f"%m_anch["rel_l2"])
    plot_pertime(pairs,"E1: точность без опорных точек (куб)","K1_E1_pertime.png")
    json.dump({"anchorfree":{"metrics":m_e1,"per_time":per_e1},
               "anchored":None if m_anch is None else {"metrics":m_anch,"per_time":per_anch},
               "cfg":{k:v for k,v in cfg_e1.items() if not callable(v)}},
              open(f"{SAVE_DIR}/e1_results.json","w"),indent=2,ensure_ascii=False)
    print("-> save_k1/e1_results.json")


# --------------------------------------------------------------------------
# Experiment E2. Seed statistics: 5 runs x {with anchors, without}
# --------------------------------------------------------------------------

if RUN_E2:
    resf=f"{SAVE_DIR}/e2_seeds.json"
    done=json.load(open(resf,encoding="utf-8")) if os.path.exists(resf) else {"anchored":{},"anchorfree":{}}
    for arm,ua_flag in [("anchored",True),("anchorfree",False)]:
        for sd_i in range(N_SEEDS):
            key=str(sd_i)
            if key in done[arm] and not FORCE_RETRAIN: continue
            seed_all(1000+sd_i)
            cfg=base_cfg(bc_ic="hard",time_marching=True,causal=True,
                         relative_anchor=ua_flag,use_anchor=ua_flag,
                         activation="adaptive",width=128,depth=4,
                         adam_per_window=1200,lbfgs_iters=1500)
            r=train(cfg)
            done[arm][key]={"rel_l2":r["metrics"]["rel_l2"],"r2":r["metrics"]["r2"],
                            "rmse":r["metrics"]["rmse"],"max_err":r["metrics"]["max_err"],
                            "time":r["metrics"]["time"]}
            json.dump(done,open(resf,"w",encoding="utf-8"),indent=2,ensure_ascii=False)
            print("[%s] сид %d: L2=%.4f (%.0f c)"%(arm,sd_i,r["metrics"]["rel_l2"],r["metrics"]["time"]))
    # summary and figure
    stats={}
    for arm in ("anchored","anchorfree"):
        v=np.array([done[arm][k]["rel_l2"] for k in sorted(done[arm])])
        stats[arm]={"n":len(v),"mean":float(v.mean()),"std":float(v.std(ddof=1) if len(v)>1 else 0.0),
                    "min":float(v.min()),"max":float(v.max()),"values":[float(x) for x in v]}
        print("%-11s: L2 = %.3f ±%.3f %%  (min %.3f, max %.3f, n=%d)"%(
              arm,100*v.mean(),100*(v.std(ddof=1) if len(v)>1 else 0),100*v.min(),100*v.max(),len(v)))
    json.dump(stats,open(f"{SAVE_DIR}/e2_stats.json","w",encoding="utf-8"),indent=2,ensure_ascii=False)
    plt.figure(figsize=(5.4,3.6))
    for i,(arm,lbl) in enumerate([("anchored","с якорями"),("anchorfree","без якорей")]):
        v=np.array(stats[arm]["values"])*100
        plt.scatter([i]*len(v),v,s=40,alpha=0.7)
        plt.errorbar([i],[v.mean()],yerr=[v.std(ddof=1) if len(v)>1 else 0],fmt="k_",ms=24,capsize=8,lw=2)
    plt.xticks([0,1],["with anchors","anchor-free"]); plt.ylabel("relative L2, %")
    plt.title("E2: spread over %d seeds (cube, 128x4)"%N_SEEDS); plt.grid(alpha=.3,axis="y")
    plt.tight_layout(); plt.savefig(f"{SAVE_DIR}/K1_E2_seeds.png"); plt.show()


# --------------------------------------------------------------------------
# Experiment E3. Equal-budget baseline: vanilla PINN vs the methodology
# --------------------------------------------------------------------------

@torch.no_grad()
def eval_plain(net,X,U_np):
    u=net(X)[:,0:1].cpu().numpy().reshape(-1); ut=np.asarray(U_np).reshape(-1)
    rel=float(np.linalg.norm(u-ut)/(np.linalg.norm(ut)+1e-12))
    return dict(rel_l2=rel, r2=float(1-np.sum((u-ut)**2)/(np.sum((ut-ut.mean())**2)+1e-12)),
                rmse=float(np.sqrt(np.mean((u-ut)**2))), max_err=float(np.max(np.abs(u-ut))))
def per_time_plain(net):
    return [[float(v),eval_plain(net,Xg[GRID_P[:,3]==v],GU[GRID_P[:,3]==v])["rel_l2"]]
            for v in np.unique(GRID_P[:,3])]

if RUN_E3:
    TOTAL_ADAM = 20 if K1_SMOKE else 9 * 1200
    baseline_width, baseline_depth = (16, 2) if K1_SMOKE else (128, 4)
    baseline_ncol, baseline_nbound = (256, 128) if K1_SMOKE else (8000, 4000)
    baseline_lbfgs = 5 if K1_SMOKE else 1500
    ckB=f"{SAVE_DIR}/e3_b0.pt"; ckM=f"{SAVE_DIR}/e3_method.pt"
    # ---- B0: vanilla PINN ----
    netB=Net(out_dim=1,width=baseline_width,depth=baseline_depth,activation="plain").to(device)
    if os.path.exists(ckB) and not FORCE_RETRAIN:
        netB.load_state_dict(torch.load(ckB,map_location=device)); print("E3: B0 загружен")
    else:
        seed_all(SEED); t0=time.time()
        opt=torch.optim.Adam(netB.parameters(),lr=1e-3)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=TOTAL_ADAM)
        Xc=colloc_plain(baseline_ncol); Xbc=bdry(baseline_nbound); Xic,uic=initial(baseline_nbound)
        for it in range(TOTAL_ADAM):
            if it%500==0: Xc=colloc_plain(baseline_ncol); Xbc=bdry(baseline_nbound); Xic,uic=initial(baseline_nbound)
            opt.zero_grad()
            L=(ad_residual_plain(netB,Xc)**2).mean() \
              +(netB(Xbc)[:,0:1]**2).mean() \
              +((netB(Xic)[:,0:1]-uic)**2).mean()
            L.backward(); opt.step(); sch.step()
        torch.save(netB.state_dict(),ckB); print("B0 обучен за %.0f c"%(time.time()-t0))
    m_b0=eval_plain(netB,Xt,TU); per_b0=per_time_plain(netB)
    # ---- B1: B0 + L-BFGS ----
    netB1=Net(out_dim=1,width=baseline_width,depth=baseline_depth,activation="plain").to(device)
    netB1.load_state_dict(netB.state_dict())
    ckB1=f"{SAVE_DIR}/e3_b1.pt"
    if os.path.exists(ckB1) and not FORCE_RETRAIN:
        netB1.load_state_dict(torch.load(ckB1,map_location=device)); print("E3: B1 загружен")
    else:
        Xc=colloc_plain(baseline_ncol); Xbc=bdry(baseline_nbound); Xic,uic=initial(baseline_nbound)
        opt2=torch.optim.LBFGS(netB1.parameters(),max_iter=baseline_lbfgs,history_size=50,
                               line_search_fn="strong_wolfe",tolerance_grad=1e-14,tolerance_change=1e-14)
        def clo():
            opt2.zero_grad()
            L=(ad_residual_plain(netB1,Xc)**2).mean()+(netB1(Xbc)[:,0:1]**2).mean() \
              +((netB1(Xic)[:,0:1]-uic)**2).mean()
            L.backward(); return L
        opt2.step(clo); torch.save(netB1.state_dict(),ckB1)
    m_b1=eval_plain(netB1,Xt,TU); per_b1=per_time_plain(netB1)
    # ---- M: methodology, no anchors, same Adam budget ----
    cfg_m=base_cfg(bc_ic="hard",time_marching=True,causal=True,use_anchor=False,
                   relative_anchor=False,activation="adaptive",width=128,depth=4,
                   adam_per_window=1200,lbfgs_iters=1500)
    if os.path.exists(ckM) and not FORCE_RETRAIN:
        netM=Net(out_dim=4,width=cfg_m["width"],depth=cfg_m["depth"],activation="adaptive").to(device)
        netM.load_state_dict(torch.load(ckM,map_location=device)); netM.eval()
        m_m=evaluate(None,netM,cfg_m,Xt,TU); per_m=per_time_grid(netM,cfg_m)
        print("E3: M загружен")
    else:
        seed_all(SEED); rM=train(cfg_m)
        netM=rM["netN"]; m_m=rM["metrics"]; per_m=rM["per_time"]
        torch.save(netM.state_dict(),ckM)
    # ---- summary ----
    print("%-34s L2=%7.4f  R2=%.5f"%("B0 ванильный (Adam)",m_b0["rel_l2"],m_b0["r2"]))
    print("%-34s L2=%7.4f  R2=%.5f"%("B1 ванильный + L-BFGS",m_b1["rel_l2"],m_b1["r2"]))
    print("%-34s L2=%7.4f  R2=%.5f"%("M  методика (anchor-free)",m_m["rel_l2"],m_m["r2"]))
    print("Выигрыш методики: x%.1f к B0, x%.1f к B1"%(m_b0["rel_l2"]/m_m["rel_l2"],m_b1["rel_l2"]/m_m["rel_l2"]))
    plot_pertime([("Ванильный PINN (Adam)",per_b0),("Ванильный + L-BFGS",per_b1),
                  ("Методика (anchor-free)",per_m)],
                 "E3: бэйзлайн против методики при равном бюджете","K1_E3_baseline.png")
    json.dump({"B0":{"metrics":m_b0,"per_time":per_b0},"B1":{"metrics":m_b1,"per_time":per_b1},
               "M":{"metrics":m_m,"per_time":per_m},"total_adam":TOTAL_ADAM},
              open(f"{SAVE_DIR}/e3_results.json","w",encoding="utf-8"),indent=2,ensure_ascii=False)
    print("-> save_k1/e3_results.json")


# --------------------------------------------------------------------------
# Experiment E4. Unified model for a family of domains (distance function
# as input)
#
# E4a. References at u0 = 0 and masked FDM (with calibration)
# --------------------------------------------------------------------------

from scipy.special import j0 as _j0, j1 as _j1, jn_zeros
_M_CYL,_N_CYL=24,16; _ALPHA=jn_zeros(0,_M_CYL); _J1A=_j1(_ALPHA); _NM_SPH=150

def cube0_at(P,N=41):
    '''Куб [0,1]^3, u0=0: только вынужденная часть ряда.'''
    # Bound the memory used by the Fourier series without changing its terms.
    batch_size = 256
    if len(P) > batch_size:
        return np.concatenate([cube0_at(P[i:i + batch_size], N)
                               for i in range(0, len(P), batch_size)])
    x,y,z,t=P[:,0],P[:,1],P[:,2],P[:,3]
    odd=np.arange(1,N+1,2); n,m,p=np.meshgrid(odd,odd,odd,indexing="ij")
    n,m,p=n.ravel(),m.ravel(),p.ravel()
    lam=A_COEFF*PI**2*(n**2+m**2+p**2); amp=64.0*Q_SOURCE/(A_COEFF*PI**5*n*m*p*(n**2+m**2+p**2))
    tr=1.0-np.exp(-lam[None,:]*t[:,None])
    sp=(np.sin(n[None,:]*PI*x[:,None])*np.sin(m[None,:]*PI*y[:,None])*np.sin(p[None,:]*PI*z[:,None]))
    return np.sum(amp[None,:]*tr*sp,axis=1).reshape(-1,1)

def cyl0_at(P,R=0.5,H=1.0,cx=0.5,cy=0.5,z0=0.0):
    '''Цилиндр r<=R, z in [z0,z0+H], u0=0: ряд Фурье-Бесселя (вынужденная часть).'''
    r=np.sqrt((P[:,0]-cx)**2+(P[:,1]-cy)**2); z=P[:,2]-z0; t=P[:,3]
    al=_ALPHA; nn=np.arange(1,2*_N_CYL,2)
    lam=A_COEFF*((al[:,None]/R)**2+(nn[None,:]*PI/H)**2)
    qmn=8*Q_SOURCE/(nn[None,:]*PI*al[:,None]*_J1A[:,None])
    Jr=_j0(np.outer(r,al/R)); Zz=np.sin(np.outer(z,nn*PI/H))
    E=1-np.exp(-lam[None,:,:]*t[:,None,None])
    return np.einsum('pm,pmn,pn->p',Jr,qmn[None]/lam[None]*E,Zz).reshape(-1,1)

def sph0_at(P,R=0.5,cx=0.5,cy=0.5,cz=0.5):
    '''Шар r<=R, u0=0: ряд синусов через w=r*u.'''
    r=np.sqrt((P[:,0]-cx)**2+(P[:,1]-cy)**2+(P[:,2]-cz)**2); t=P[:,3]
    n=np.arange(1,_NM_SPH+1); lam=A_COEFF*(n*PI/R)**2
    bn=2*Q_SOURCE*R*((-1)**(n+1))/(n*PI)
    tr=bn/lam*(1-np.exp(-np.outer(t,lam))); S=np.sin(np.outer(r,n*PI/R))
    return (np.sum(tr*S,axis=1)/np.maximum(r,1e-12)).reshape(-1,1)

def fdm_masked(w_np,Nspace=64,t_end=1.0,save_t=tuple(np.round(np.linspace(0.1,1.0,10),3)),safety=0.4):
    '''Явный МКР на декартовой сетке [0,1]^3 с маской области (u=0 вне и на границе), u0=0.'''
    g=np.linspace(0,1,Nspace+1); X,Y,Z=np.meshgrid(g,g,g,indexing="ij")
    Pn=np.column_stack([X.ravel(),Y.ravel(),Z.ravel(),np.zeros(X.size)])
    inside=(w_np(Pn)>0).reshape(X.shape)
    inside[0,:,:]=inside[-1,:,:]=inside[:,0,:]=inside[:,-1,:]=inside[:,:,0]=inside[:,:,-1]=False
    h=1.0/Nspace; dt=safety*h*h/(6*A_COEFF); nsteps=int(math.ceil(t_end/dt)); dt=t_end/nsteps
    c=A_COEFF*dt/(h*h); u=np.zeros_like(X); snaps={}; got=set()
    for s in range(1,nsteps+1):
        lap=np.zeros_like(u)
        lap[1:-1,1:-1,1:-1]=(u[2:,1:-1,1:-1]+u[:-2,1:-1,1:-1]+u[1:-1,2:,1:-1]+u[1:-1,:-2,1:-1]
                             +u[1:-1,1:-1,2:]+u[1:-1,1:-1,:-2]-6*u[1:-1,1:-1,1:-1])
        u=u+c*lap+dt*Q_SOURCE; u[~inside]=0.0
        tc=s*dt
        for tv in save_t:
            if tv not in got and abs(tc-tv)<=dt/2: snaps[tv]=u.copy(); got.add(tv)
    return g,inside,snaps

def trilinear(g,Fld,P):
    n=len(g)-1; s=np.clip(P[:,:3],0.0,1.0)*n
    i=np.clip(np.floor(s).astype(int),0,n-1); f=s-i
    out=np.zeros(len(P))
    for a in (0,1):
        for b in (0,1):
            for c in (0,1):
                wgt=((f[:,0] if a else 1-f[:,0])*(f[:,1] if b else 1-f[:,1])*(f[:,2] if c else 1-f[:,2]))
                out+=wgt*Fld[i[:,0]+a,i[:,1]+b,i[:,2]+c]
    return out

def fdm_masked_cached(name,w_np,Nspace=64):
    fn=f"{SAVE_DIR}/fdm_{name}_{Nspace}.npz"
    if os.path.exists(fn):
        d=np.load(fn); g=d["g"]; inside=d["inside"]
        snaps={float(k[1:]):d[k] for k in d.files if k.startswith("u")}
        return g,inside,snaps
    t0=time.time(); g,inside,snaps=fdm_masked(w_np,Nspace)
    np.savez_compressed(fn,g=g,inside=inside,**{("u%g"%t):u for t,u in snaps.items()})
    print("  МКР(маска) %s N=%d: %.0f c -> кэш %s"%(name,Nspace,time.time()-t0,fn))
    return g,inside,snaps

def fdm_ref_richardson(name,w_np):
    '''Эталон повышенной точности для криволинейной границы: Ричардсон-экстраполяция
       4*u64 - 3*u48 по двум сеткам. Ошибка staircase-Дирихле ~ O(h), поэтому экстраполяция
       по h почти полностью её снимает (проверено на шаре в ячейке калибровки).'''
    g48,_,s48=fdm_masked_cached(name,w_np,48); g64,_,s64=fdm_masked_cached(name,w_np,64)
    def ref(tv,P): return 4.0*trilinear(g64,s64[tv],P)-3.0*trilinear(g48,s48[tv],P)
    return ref

def geom_fdm_ref(fname,w_np,has_analytic):
    '''МКР-эталон для оценки: одиночная сетка N=64 там, где есть точный ряд (МКР — лишь
       вторая, подтверждающая кривая), и Ричардсон (две сетки) для эллипсоида, где МКР —
       единственный эталон и его точность критична.'''
    if has_analytic:
        g,_,s=fdm_masked_cached(fname,w_np,64)
        return lambda tv,P: trilinear(g,s[tv],P)
    return fdm_ref_richardson(fname,w_np)

# --- [merged] smoke-test budget for the finite-difference references -------
# The explicit FDM reference at N = 64 needs about 3 x 10^4 time steps on a
# 65^3 grid. Under K1_SMOKE the grid is coarsened so the pipeline can be
# executed quickly; the resulting reference is far too crude for the paper.
if K1_SMOKE:
    _fdm_cached_full = fdm_masked_cached

    def fdm_masked_cached(name, w_np, Nspace=64):
        return _fdm_cached_full(name, w_np, 12)


# Calibrate the masked FDM on the sphere against the exact series. The only
# domain without analytics, the ellipsoid, inherits the same order of accuracy.
# The cache name "sph" matches G_SPH.fname, so these grids are reused later.
def w_sph_np(P,R=0.5):
    rr2=(P[:,0]-0.5)**2+(P[:,1]-0.5)**2+(P[:,2]-0.5)**2
    return 1.0-rr2/R**2
if RUN_E4:
    g48,_,s48=fdm_masked_cached("sph",w_sph_np,48); g64,_,s64=fdm_masked_cached("sph",w_sph_np,64)
    rng=np.random.default_rng(5)
    Pc=rng.random((40000,3)); Pc=Pc[w_sph_np(np.column_stack([Pc,np.zeros(len(Pc))]))>0][:8000]
    inr=w_sph_np(np.column_stack([Pc,np.zeros(len(Pc))]))>0.05
    CAL={}
    for tag in ("N48","N64","richardson"):
        errs=[]
        for tv in (0.3,0.5,1.0):   # times from save_t (0.1..1.0); 0.25 is not in it
            P4=np.column_stack([Pc,np.full(len(Pc),tv)])
            if tag=="N48":   uf=trilinear(g48,s48[tv],P4)
            elif tag=="N64": uf=trilinear(g64,s64[tv],P4)
            else:            uf=4.0*trilinear(g64,s64[tv],P4)-3.0*trilinear(g48,s48[tv],P4)
            ua=sph0_at(P4).ravel()
            errs.append(float(np.linalg.norm((uf-ua)[inr])/np.linalg.norm(ua[inr])))
        CAL[tag]=errs
        print("Калибровка МКР(маска, интерьер), шар, %-10s: relL2(МКР vs ряд) = %s"%(
              tag,", ".join("%.4f"%e for e in errs)))
    FDM_REF_ERR=float(np.mean(CAL["richardson"]))   # Richardson reference for the ellipsoid
    print("=> точность эталона для эллипсоида (Ричардсон 4·64−3·48): ~%.2f %% "
          "(против ~%.2f %% у одиночной N=64) — учитывать при чтении zero-shot ошибок эллипсоида"%(
          100*FDM_REF_ERR,100*float(np.mean(CAL["N64"]))))
    json.dump({"cal":CAL,"ref_err_richardson":FDM_REF_ERR},
              open(f"{SAVE_DIR}/e4_fdm_calibration.json","w"),indent=2)


# --------------------------------------------------------------------------
# E4b. Geometries: smooth distance functions w, sampling, references
# --------------------------------------------------------------------------

CTR=0.5
# Distance functions and their closed-form gradient, attached as wt.grad and
# used by compose_u. Faster and more accurate than autodiff. .grad(X)->(N,3).
def w_cube_t(X):
    x,y,z=X[:,0:1],X[:,1:2],X[:,2:3]
    return 64.0*x*(1-x)*y*(1-y)*z*(1-z)
def _w_cube_grad(X):
    x,y,z=X[:,0:1],X[:,1:2],X[:,2:3]
    return torch.cat([64.0*(1-2*x)*y*(1-y)*z*(1-z),
                      64.0*x*(1-x)*(1-2*y)*z*(1-z),
                      64.0*x*(1-x)*y*(1-y)*(1-2*z)],1)
w_cube_t.grad=_w_cube_grad
def w_cube_np(P):
    x,y,z=P[:,0],P[:,1],P[:,2]
    return 64.0*x*(1-x)*y*(1-y)*z*(1-z)
def make_w_cyl(R=0.5,H=1.0,z0=0.0):
    def wt(X):
        rr2=(X[:,0:1]-CTR)**2+(X[:,1:2]-CTR)**2; zz=X[:,2:3]-z0
        return (1.0-rr2/R**2)*4.0*zz*(H-zz)/H**2
    def wgt(X):
        x,y=X[:,0:1],X[:,1:2]; zz=X[:,2:3]-z0
        B=4.0*zz*(H-zz)/H**2; A=1.0-((x-CTR)**2+(y-CTR)**2)/R**2
        return torch.cat([(-2*(x-CTR)/R**2)*B,(-2*(y-CTR)/R**2)*B,A*(4.0*(H-2*zz)/H**2)],1)
    wt.grad=wgt
    def wnp(P):
        rr2=(P[:,0]-CTR)**2+(P[:,1]-CTR)**2; zz=P[:,2]-z0
        return (1.0-rr2/R**2)*4.0*zz*(H-zz)/H**2
    return wt,wnp
def make_w_ell(ax=(0.5,0.4,0.3)):
    def wt(X):
        f2=((X[:,0:1]-CTR)/ax[0])**2+((X[:,1:2]-CTR)/ax[1])**2+((X[:,2:3]-CTR)/ax[2])**2
        return 1.0-f2
    def wgt(X):
        return torch.cat([-2*(X[:,0:1]-CTR)/ax[0]**2,-2*(X[:,1:2]-CTR)/ax[1]**2,-2*(X[:,2:3]-CTR)/ax[2]**2],1)
    wt.grad=wgt
    def wnp(P):
        f2=((P[:,0]-CTR)/ax[0])**2+((P[:,1]-CTR)/ax[1])**2+((P[:,2]-CTR)/ax[2])**2
        return 1.0-f2
    return wt,wnp
def w_sph_t(X,R=0.5):
    rr2=(X[:,0:1]-CTR)**2+(X[:,1:2]-CTR)**2+(X[:,2:3]-CTR)**2
    return 1.0-rr2/R**2
def _w_sph_grad(X,R=0.5):
    return torch.cat([-2*(X[:,0:1]-CTR)/R**2,-2*(X[:,1:2]-CTR)/R**2,-2*(X[:,2:3]-CTR)/R**2],1)
w_sph_t.grad=_w_sph_grad

class GeomU:
    '''Геометрия для единой модели: w (torch+numpy), выборки, эталон.'''
    def __init__(self,name,fname,wt,wnp,ref_at,bdry_np,has_analytic=True):
        self.name,self.fname,self.wt,self.wnp=name,fname,wt,wnp
        self.ref_at,self.bdry_np,self.has_analytic=ref_at,bdry_np,has_analytic
    def colloc(self,n,t_max=1.0):
        pts=[]; got=0
        while got<n:
            C=np.random.rand(int(n*2.5),3)
            ok=C[self.wnp(np.column_stack([C,np.zeros(len(C))]))>0]
            pts.append(ok); got+=len(ok)
        C=np.concatenate(pts)[:n]
        t=np.random.rand(n,1); k=n//2; t[:k]=t[:k]**2; t*=t_max
        return tt(np.concatenate([C,t],1))
    def eval_cloud(self,n,seed=123):
        rng=np.random.default_rng(seed); pts=[]; got=0
        while got<n:
            C=rng.random((int(n*2.5),3))
            ok=C[self.wnp(np.column_stack([C,np.zeros(len(C))]))>0]
            pts.append(ok); got+=len(ok)
        return np.concatenate(pts)[:n]

# --- boundary samplers, for the point-cloud figures only ---
def bdry_cube_np(n):
    X=np.random.rand(n,3); f=np.random.randint(0,3,n); s=np.random.randint(0,2,n).astype(float)
    X[np.arange(n),f]=s; return X
def make_bdry_cyl(R=0.5,H=1.0,z0=0.0):
    def b(n):
        nl=int(2*n/3); nt=(n-nl)//2; nb=n-nl-nt
        th=np.random.rand(nl)*2*PI
        xl=np.column_stack([CTR+R*np.cos(th),CTR+R*np.sin(th),z0+np.random.rand(nl)*H])
        def cap(k,zc):
            rr=R*np.sqrt(np.random.rand(k)); a=np.random.rand(k)*2*PI
            return np.column_stack([CTR+rr*np.cos(a),CTR+rr*np.sin(a),np.full(k,zc)])
        return np.concatenate([xl,cap(nt,z0+H),cap(nb,z0)])
    return b
def bdry_sph_np(n,R=0.5):
    d=np.random.randn(n,3); d/=np.linalg.norm(d,axis=1,keepdims=True)
    return np.array([CTR,CTR,CTR])+R*d
def make_bdry_ell(ax=(0.5,0.4,0.3)):
    def b(n):
        d=np.random.randn(n,3); d/=np.linalg.norm(d,axis=1,keepdims=True)
        rho=1.0/np.sqrt((d[:,0]/ax[0])**2+(d[:,1]/ax[1])**2+(d[:,2]/ax[2])**2)
        return np.array([CTR,CTR,CTR])+d*rho[:,None]
    return b

wt_ell,wnp_ell=make_w_ell((0.5,0.4,0.3))
wt_cylP,wnp_cylP=make_w_cyl(0.35,0.8,0.1)

# --- parametric sphere with a closed-form gradient ---
def make_w_sph(R=0.5):
    def wt(X):
        rr2=(X[:,0:1]-CTR)**2+(X[:,1:2]-CTR)**2+(X[:,2:3]-CTR)**2; return 1.0-rr2/R**2
    def wgt(X): return torch.cat([-2*(X[:,0:1]-CTR)/R**2,-2*(X[:,1:2]-CTR)/R**2,-2*(X[:,2:3]-CTR)/R**2],1)
    wt.grad=wgt
    def wnp(P):
        rr2=(P[:,0]-CTR)**2+(P[:,1]-CTR)**2+(P[:,2]-CTR)**2; return 1.0-rr2/R**2
    return wt,wnp
def make_bdry_sph(R=0.5):
    def b(n):
        d=np.random.randn(n,3); d/=np.linalg.norm(d,axis=1,keepdims=True); return np.array([CTR,CTR,CTR])+R*d
    return b
def geom_cyl(R,H):
    wt,wnp=make_w_cyl(R,H,0.0)
    return GeomU("цил R=%.2f H=%.1f"%(R,H),"cyl%02d%02d"%(round(R*100),round(H*10)),wt,wnp,lambda P: cyl0_at(P,R,H),make_bdry_cyl(R,H,0.0))
def geom_sph(R):
    wt,wnp=make_w_sph(R)
    return GeomU("шар R=%.2f"%R,"sph%02d"%round(R*100),wt,wnp,lambda P: sph0_at(P,R),make_bdry_sph(R))

G_CUBE=GeomU("куб","cube",w_cube_t,w_cube_np,cube0_at,bdry_cube_np)
# Rich family: spans the descriptor range, so zero-shot is interpolation
TRAIN_GEOMS=[G_CUBE, geom_cyl(0.5,1.0), geom_cyl(0.4,1.0), geom_cyl(0.3,1.0),
             geom_sph(0.5), geom_sph(0.42), geom_sph(0.35)]
# zero-shot: unseen intermediate sizes of the same family, with analytics
ZS_GEOMS=[geom_cyl(0.45,1.0), geom_sph(0.38)]
# out-of-family (anisotropic ellipsoid, other height): extrapolation
G_ELL =GeomU("эллипсоид (out-of-family)","ell",wt_ell,wnp_ell,None,make_bdry_ell((0.5,0.4,0.3)),has_analytic=False)
G_CYLP=GeomU("цил R=0.35 H=0.8 (out-of-family)","cylP",wt_cylP,wnp_cylP,lambda P: cyl0_at(P,0.35,0.8,z0=0.1),make_bdry_cyl(0.35,0.8,0.1))
OOF_GEOMS=[G_ELL,G_CYLP]

# --- Conditioning: shape descriptors (volume V, mean ADF <w>, size V^(1/3)) ---
NG=3
def gfeat_for(wnp):
    rng=np.random.default_rng(0); P=rng.random((300000,4)); ins=wnp(P)>0; V=float(ins.mean()); wv=wnp(P)[ins]
    return np.array([V,float(wv.mean()),V**(1./3.)])
_ALLG=TRAIN_GEOMS+ZS_GEOMS+OOF_GEOMS
for gg in _ALLG: gg.gf=gfeat_for(gg.wnp)
_GFM=np.mean([gg.gf for gg in TRAIN_GEOMS],0); _GFS=np.std([gg.gf for gg in TRAIN_GEOMS],0)+1e-9
for gg in _ALLG: gg.wt.gfeat=tt(((gg.gf-_GFM)/_GFS).reshape(1,-1))
print("Обучение (%d форм):"%len(TRAIN_GEOMS),[g.fname for g in TRAIN_GEOMS])
print("Zero-shot (интерполяция):",[g.fname for g in ZS_GEOMS],"| out-of-family:",[g.fname for g in OOF_GEOMS])


# --------------------------------------------------------------------------
# E4c. Composite of the unified model and its training
# --------------------------------------------------------------------------

def _wgrad_auto(wt,X):
    # fallback: grad w by autodiff; enable_grad so it works under no_grad too
    with torch.enable_grad():
        Xp=X[:,:3].detach().requires_grad_(True); w=wt(Xp)
        gw,=torch.autograd.grad(w.sum(),Xp,create_graph=False)
    return gw.detach()
def compose_u(netN,X,wt):
    w=wt(X)
    gw=wt.grad(X) if hasattr(wt,"grad") else _wgrad_auto(wt,X)   # closed-form grad w
    gf=wt.gfeat.expand(X.shape[0],-1)   # shape descriptors: they calibrate the amplitude
    raw=netN(torch.cat([X,w,gw,gf],1))  # input (x,y,z,t,w,grad w,gfeat) -> in_dim = 8 + NG
    u=X[:,3:4]*w*raw[:,0:1]             # grad w removes the p=grad u bottleneck
    return u, raw[:,1:2], raw[:,2:3], raw[:,3:4]

def residual_u(netN,X,wt,causal_eps=None):
    N=X.shape[0]; parts=[X]
    for d in range(4): parts.append(X+_EYE[d]); parts.append(X-_EYE[d])
    Xb=torch.cat(parts,0)
    u_b,px_b,py_b,pz_b=compose_u(netN,Xb,wt)
    def bl(a,i): return a[i*N:(i+1)*N]
    inv=1.0/(2*FD_H)
    u_x=(bl(u_b,1)-bl(u_b,2))*inv; u_y=(bl(u_b,3)-bl(u_b,4))*inv
    u_z=(bl(u_b,5)-bl(u_b,6))*inv; u_t=(bl(u_b,7)-bl(u_b,8))*inv
    pxx=(bl(px_b,1)-bl(px_b,2))*inv; pyy=(bl(py_b,3)-bl(py_b,4))*inv; pzz=(bl(pz_b,5)-bl(pz_b,6))*inv
    px,py,pz=bl(px_b,0),bl(py_b,0),bl(pz_b,0)
    e1,e2,e3=px-u_x,py-u_y,pz-u_z
    e4=u_t-A_COEFF*(pxx+pyy+pzz)-Q_SOURCE
    if causal_eps is not None:
        t=X[:,3].detach(); r2=(e4.detach()**2).squeeze(-1); o=torch.argsort(t)
        cum=torch.zeros_like(r2); cum[o]=torch.cumsum(r2[o],0)-r2[o]
        e4=e4*torch.sqrt(torch.exp(-causal_eps*cum)+1e-12).unsqueeze(-1)
    return e1,e2,e3,e4

@torch.no_grad()
def eval_u(netN,geom,X,U_np):
    u=compose_u(netN,X,geom.wt)[0].cpu().numpy().reshape(-1); ut=np.asarray(U_np).reshape(-1)
    rel=float(np.linalg.norm(u-ut)/(np.linalg.norm(ut)+1e-12))
    return dict(rel_l2=rel, r2=float(1-np.sum((u-ut)**2)/(np.sum((ut-ut.mean())**2)+1e-12)),
                rmse=float(np.sqrt(np.mean((u-ut)**2))), max_err=float(np.max(np.abs(u-ut))))

def train_unified(geoms,cfg,ckpt,verbose=True,anchor=False):
    netN=Net(out_dim=4,width=cfg["width"],depth=cfg["depth"],activation=cfg["activation"],in_dim=8+NG).to(device)
    if os.path.exists(ckpt) and not FORCE_RETRAIN:
        netN.load_state_dict(torch.load(ckpt,map_location=device)); netN.eval()
        print("загружен чекпойнт",ckpt); return netN,None
    # held-out tracking, trained geometries only, they have analytics
    vals=[]
    for g_ in geoms:
        C=g_.eval_cloud(2500,seed=321)
        P4=np.column_stack([C,np.random.default_rng(9).random((len(C),1))])
        vals.append((tt(P4),g_.ref_at(P4)))
    anch=[]
    if anchor:
        for g_ in geoms:
            Xag=g_.colloc(cfg["n_anchor"]).cpu().numpy()
            anch.append((tt(Xag),tt(g_.ref_at(Xag))))
    def sample(tm): return [g_.colloc(cfg["n_colloc"],tm) for g_ in geoms]
    def accum_backward(batches):
        # one geometry at a time: backward frees the graph, so the peak is one
        # geometry, not three, and 256x5 fits in 3 GB. Returns the total loss.
        tot=0.0
        for bi,(g_,Xc) in enumerate(zip(geoms,batches)):
            e1,e2,e3,e4=residual_u(netN,Xc,g_.wt,cfg["causal_eps"] if cfg["causal"] else None)
            L=(e1**2).mean()+(e2**2).mean()+(e3**2).mean()+(e4**2).mean()
            if anchor:
                Xag,Uag=anch[bi]
                ae=(compose_u(netN,Xag,g_.wt)[0]-Uag)/(Uag.abs()+cfg["rel_eps"])
                L=L+50*(ae**2).mean()
            L.backward(); tot+=float(L.detach())
        return tot
    opt=torch.optim.Adam(netN.parameters(),lr=cfg["lr"]); t0=time.time(); gstep=0
    hist={"it":[],"val":[]}
    wins=cfg["windows"] if cfg["time_marching"] else [1.0]
    iters=cfg["adam_per_window"] if cfg["time_marching"] else cfg["adam_iters"]
    for tm in wins:
        for gr in opt.param_groups: gr["lr"]=cfg["lr"]
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=iters)
        batches=sample(tm)
        for it in range(iters):
            if it%500==0: batches=sample(tm)
            opt.zero_grad(); accum_backward(batches); opt.step(); sch.step(); gstep+=1
            if gstep%cfg["eval_every"]==0:
                v=float(np.mean([eval_u(netN,g_,Xv_,Uv_)["rel_l2"] for g_,(Xv_,Uv_) in zip(geoms,vals)]))
                hist["it"].append(gstep); hist["val"].append(v)
        if verbose:
            vv=[eval_u(netN,g_,Xv_,Uv_)["rel_l2"] for g_,(Xv_,Uv_) in zip(geoms,vals)]
            print("  окно t<=%.2f: val L2 = %s (%.0f c)"%(tm,", ".join("%s %.4f"%(g_.fname,v) for g_,v in zip(geoms,vv)),time.time()-t0))
    if cfg["lbfgs"]:
        batches=sample(1.0)
        opt2=torch.optim.LBFGS(netN.parameters(),max_iter=cfg["lbfgs_iters"],history_size=100,
                               line_search_fn="strong_wolfe",tolerance_grad=1e-16,tolerance_change=1e-16)
        def clo(): opt2.zero_grad(); tot=accum_backward(batches); return torch.tensor(tot)
        opt2.step(clo)
    torch.save(netN.state_dict(),ckpt)
    print("обучение %.0f c -> %s"%(time.time()-t0,ckpt))
    return netN,hist


# --------------------------------------------------------------------------
# E4d. Training the unified model (cube + cylinder + sphere jointly)
# --------------------------------------------------------------------------

if RUN_E4:
    # Unified conditioned model, <1% without anchors. Two things matter:
    # causal=False, or training falls into the trivial minimum u=0; and the
    # gfeat descriptors, without which the error sticks at ~11% because the
    # network regresses the amplitude to the family mean.
    cfg_u=base_cfg(time_marching=False,causal=False,activation="adaptive",lbfgs=True,
                   width=128,depth=5,adam_iters=2000,lbfgs_iters=7500,
                   n_colloc=2000,n_anchor=6000)
    seed_all(SEED)
    netU,histU=train_unified(TRAIN_GEOMS,cfg_u,f"{SAVE_DIR}/e4_unified.pt",
                             verbose=True,anchor=USE_ANCHOR_UNIFIED)
    print("Параметров:",sum(p.numel() for p in netU.parameters()),
          "| форм:",len(TRAIN_GEOMS),"| режим:","data-assisted" if USE_ANCHOR_UNIFIED else "anchor-free (в статью)")


# --------------------------------------------------------------------------
# E4e. Evaluating the unified model: held-out metrics, error curves, fields, point clouds
# --------------------------------------------------------------------------

TIMES10=tuple(np.round(np.linspace(0.1,1.0,10),3))
E4_FDM_CONFIRM=False   # True: also check against the masked FDM (slow). Analytics
                       # suffice where available; the ellipsoid always uses FDM.
def eval_geom_full(netN,geom,tag,zero_shot=False):
    print("="*70); print("%s [%s]"%(geom.name,"ZERO-SHOT (без обучения)" if zero_shot else "обучалась"))
    # reference: analytics where available, else the masked FDM
    ref=(geom_fdm_ref(geom.fname,geom.wnp,geom.has_analytic)
         if (E4_FDM_CONFIRM or not geom.has_analytic) else (lambda tv,P: geom.ref_at(P).ravel()))
    # --- held-out metrics ---
    if geom.has_analytic:
        C=geom.eval_cloud(512 if K1_SMOKE else 20000,seed=777)
        P4=np.column_stack([C,np.random.default_rng(77).random((len(C),1))])
        m=eval_u(netN,geom,tt(P4),geom.ref_at(P4))
    else:
        C=geom.eval_cloud(128 if K1_SMOKE else 2000,seed=777); rows=[]
        for tv in TIMES10:
            rows.append(np.column_stack([C,np.full(len(C),tv)]))
        P4=np.concatenate(rows); Uref=np.concatenate([ref(tv,P4[i*len(C):(i+1)*len(C)])
                                                      for i,tv in enumerate(TIMES10)]).reshape(-1,1)
        m=eval_u(netN,geom,tt(P4),Uref)
        # interior subsample (w>0.05): less staircase-boundary error
        wsel=geom.wnp(P4)>0.05
        m["rel_l2_interior"]=eval_u(netN,geom,tt(P4[wsel]),Uref[wsel])["rel_l2"]
    print("  held-out: L2=%.4f  R2=%.5f  RMSE=%.2e  max=%.2e"%(m["rel_l2"],m["r2"],m["rmse"],m["max_err"]))
    if "rel_l2_interior" in m: print("  (внутр. w>0.05: L2=%.4f; точность эталона МКР ~%.3f)"%(m["rel_l2_interior"],FDM_REF_ERR))
    # --- error vs time, against FDM and against analytics ---
    C3=geom.eval_cloud(128 if K1_SMOKE else 3000,seed=555)
    e_fdm=[]; e_an=[] if geom.has_analytic else None
    for tv in TIMES10:
        P4=np.column_stack([C3,np.full(len(C3),tv)])
        with torch.no_grad(): up=compose_u(netN,tt(P4),geom.wt)[0].cpu().numpy().ravel()
        uf=ref(tv,P4)
        e_fdm.append(float(np.linalg.norm(up-uf)/(np.linalg.norm(uf)+1e-12)))
        if geom.has_analytic:
            ua=geom.ref_at(P4).ravel()
            e_an.append(float(np.linalg.norm(up-ua)/np.linalg.norm(ua)))
    ttl="%s: единая модель%s"%(geom.name," — zero-shot" if zero_shot else "")
    plot_pertime_dual(list(TIMES10),e_fdm,e_an,ttl,"K1_E4_%s_pertime.png"%geom.fname)
    # --- fields: slice z=0.5, t=0.5 ---
    t_show=0.5; G=16 if K1_SMOKE else 64; axl=np.linspace(0,1,G)
    XX,YY=np.meshgrid(axl,axl,indexing="ij")
    P2=np.column_stack([XX.ravel(),YY.ravel(),np.full(XX.size,0.5),np.full(XX.size,t_show)])
    msk=(geom.wnp(P2)>0).reshape(G,G)
    with torch.no_grad(): up=compose_u(netN,tt(P2),geom.wt)[0].cpu().numpy().reshape(G,G)
    uf=ref(t_show,P2).reshape(G,G)
    ua=geom.ref_at(P2).reshape(G,G) if geom.has_analytic else None
    up[~msk]=np.nan; uf[~msk]=np.nan
    if ua is not None: ua[~msk]=np.nan
    fields5(up,ua,uf,[0,1,0,1],"%s, slice z=0.5, t=%.1f"%(geom.name,t_show),
            "K1_E4_%s_fields.png"%geom.fname,("x","y"))
    # --- point cloud ---
    scatter3d(geom.colloc(2500).cpu().numpy(),"Геометрия: %s"%geom.name,
              "K1_E4_%s_geom.png"%geom.fname,Xbd=geom.bdry_np(1500))
    return {"name":geom.name,"zero_shot":zero_shot,"metrics":m,
            "per_time_fdm":[[float(t),e] for t,e in zip(TIMES10,e_fdm)],
            "per_time_an":None if e_an is None else [[float(t),e] for t,e in zip(TIMES10,e_an)]}

if RUN_E4:
    E4RES={"unified":{},"zero_shot":{},"anchor_mode":bool(USE_ANCHOR_UNIFIED),"fdm_ref_err":FDM_REF_ERR}
    for g_ in TRAIN_GEOMS:
        E4RES["unified"][g_.fname]=eval_geom_full(netU,g_,g_.fname,zero_shot=False)
    json.dump(E4RES,open(f"{SAVE_DIR}/e4_results.json","w",encoding="utf-8"),indent=2,ensure_ascii=False)


# --------------------------------------------------------------------------
# E4f. Zero-shot: unseen geometries without retraining
# --------------------------------------------------------------------------

if RUN_E4:
    for g_ in ZS_GEOMS:
        E4RES["zero_shot"][g_.fname]=eval_geom_full(netU,g_,g_.fname,zero_shot=True)
    json.dump(E4RES,open(f"{SAVE_DIR}/e4_results.json","w",encoding="utf-8"),indent=2,ensure_ascii=False)
    print()
    print("СВОДКА E4 (единая модель, %s):"%("data-assisted" if USE_ANCHOR_UNIFIED else "anchor-free"))
    for grp,lbl in (("unified","обучалась"),("zero_shot","ZERO-SHOT")):
        for k,v in E4RES[grp].items():
            print("  %-24s [%s]  L2=%.4f  R2=%.5f"%(v["name"],lbl,v["metrics"]["rel_l2"],v["metrics"]["r2"]))
    print("-> save_k1/e4_results.json")


# --------------------------------------------------------------------------
# E4g. Specialists: the same network trained on a single geometry
# --------------------------------------------------------------------------

if RUN_E4 and RUN_E4_SPECIALISTS:
    SPEC={}
    for g_ in TRAIN_GEOMS:
        seed_all(SEED)
        netS,_=train_unified([g_],cfg_u,f"{SAVE_DIR}/e4_spec_{g_.fname}.pt",
                             verbose=True,anchor=USE_ANCHOR_UNIFIED)
        C=g_.eval_cloud(512 if K1_SMOKE else 20000,seed=777)
        P4=np.column_stack([C,np.random.default_rng(77).random((len(C),1))])
        mS=eval_u(netS,g_,tt(P4),g_.ref_at(P4))
        SPEC[g_.fname]={"name":g_.name,"metrics":mS}
        print("СПЕЦИАЛИСТ %-10s: L2=%.4f  R2=%.5f"%(g_.name,mS["rel_l2"],mS["r2"]))
    print()
    print("%-12s %14s %14s"%("Геометрия","специалист","единая"))
    for g_ in TRAIN_GEOMS:
        print("%-12s %13.4f%% %13.4f%%"%(g_.name,100*SPEC[g_.fname]["metrics"]["rel_l2"],
              100*E4RES["unified"][g_.fname]["metrics"]["rel_l2"]))
    json.dump(SPEC,open(f"{SAVE_DIR}/e4_specialists.json","w",encoding="utf-8"),indent=2,ensure_ascii=False)
    print("-> save_k1/e4_specialists.json")


# --------------------------------------------------------------------------
# Experiment E5. Heating of a part: engineering quantities from the unified model
# --------------------------------------------------------------------------

RUN_E5 = True   # раздел «нагрев» (нужна обученная netU из E4)

def _u_pinn(netN, geom):
    def f(P):
        with torch.no_grad(): return compose_u(netN, tt(P), geom.wt)[0].cpu().numpy().ravel()
    return f

def heating_curves(u_of_P, geom, times, n=12000, seed=2024, chunk=4000):
    '''<u>(t) (МК по объёму) и u_center(t). u_of_P(P4:(M,4))->(M,); чанкуется по строкам.'''
    C = geom.eval_cloud(n, seed=seed)
    ctr = np.array([[0.52,0.5,0.5]]) if geom.fname.startswith("sph") else np.array([[0.5,0.5,0.5]])  # ряд шара 0/0 в r=0
    def ev(P):
        return np.concatenate([np.asarray(u_of_P(P[i:i+chunk])).reshape(-1) for i in range(0,len(P),chunk)])
    mean_t, peak_t = [], []
    for t in times:
        u = ev(np.column_stack([C, np.full(len(C), t)]))
        mean_t.append(float(u.mean())); peak_t.append(float(ev(np.column_stack([ctr,[[t]]]))[0]))
    return np.array(mean_t), np.array(peak_t)

def time_constant(times, curve, frac):
    '''Первое время, когда curve>=frac*curve[-1] (лин. интерполяция).'''
    ss=curve[-1]; tgt=frac*ss; t=np.asarray(times)
    for i in range(1,len(t)):
        if curve[i]>=tgt: return float(t[i-1]+(t[i]-t[i-1])*(tgt-curve[i-1])/(curve[i]-curve[i-1]+1e-30))
    return float(t[-1])

def phys_map(L, alpha, S):
    t_c=0.5*L**2/alpha; return dict(t_c=t_c, T_c=S*t_c)

# иллюстративные материалы: alpha [м²/с], rho*cp [Дж/(м³·К)], объёмное тепловыделение [Вт/м³]
PHYS_CASES = [
    dict(label="Steel billet, L=5 cm (heat treatment)", L=0.05, alpha=1.2e-5, rho_cp=3.9e6, P_vol=1.0e6),
    dict(label="Polymer/composite block, L=8 cm (overheating risk)", L=0.08, alpha=1.3e-7, rho_cp=1.9e6, P_vol=3.0e4),
]


# --------------------------------------------------------------------------
# E5a. Heating curves and time constants (PINN vs analytical)
# --------------------------------------------------------------------------

if RUN_E4 and RUN_E5:
    TH=np.round(np.linspace(0.0,1.0,26),3)
    E5={"nondim":{}, "times":list(TH)}
    fig,ax=plt.subplots(1,2,figsize=(11,3.8))
    # 3 представителя для наглядного сравнения форм: куб, цилиндр R=0.5, шар R=0.5
    HEAT_GEOMS=[gg for fn in ("cube","cyl5010","sph50") for gg in TRAIN_GEOMS if gg.fname==fn]
    COLS=["#1f77b4","#2ca02c","#d62728"]; E5["heat_keys"]=[gg.fname for gg in HEAT_GEOMS]
    print("%-14s | u_max(ss) PINN/аналит | <u>(ss) PINN/аналит | t63 | t95"%"форма")
    print("-"*86)
    for i,g_ in enumerate(HEAT_GEOMS):
        mp,pp=heating_curves(_u_pinn(netU,g_),g_,TH,n=256 if K1_SMOKE else 12000)                    # PINN
        ma,pa=heating_curves(g_.ref_at,g_,TH,n=256 if K1_SMOKE else 12000)                          # аналитика
        t63,t95=time_constant(TH,pp,1-1/np.e),time_constant(TH,pp,0.95)
        E5["nondim"][g_.fname]={"name":g_.name,"mean_pinn":mp.tolist(),"peak_pinn":pp.tolist(),
                                "mean_ref":ma.tolist(),"peak_ref":pa.tolist(),
                                "u_max_ss":float(pp[-1]),"u_mean_ss":float(mp[-1]),
                                "u_max_ss_ref":float(pa[-1]),"t63":t63,"t95":t95}
        c=COLS[i]
        ax[0].plot(TH,pp,"-",color=c,label="%s (PINN)"%g_.name); ax[0].plot(TH,pa,"o",color=c,ms=3,alpha=.5)
        ax[1].plot(TH,mp,"-",color=c,label=g_.name); ax[1].plot(TH,ma,"o",color=c,ms=3,alpha=.5)
        print("%-9s |   %.4f / %.4f    |   %.4f / %.4f   | %.3f | %.3f"%(
              g_.name,pp[-1],pa[-1],mp[-1],ma[-1],t63,t95))
    ax[0].set_title("peak temperature u_max(t)"); ax[1].set_title("volume mean <u>(t)")
    for a_ in ax: a_.set_xlabel("t (dimensionless)"); a_.set_ylabel("u"); a_.grid(alpha=.3); a_.legend(fontsize=8)
    ax[0].plot([],[],"ko",ms=3,alpha=.5,label="analytical"); ax[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{SAVE_DIR}/K1_E5_heating_curves.png"); plt.show()
    print("-> save_k1/K1_E5_heating_curves.png")


# --------------------------------------------------------------------------
# E5b. Shape comparison and conversion to physical units
# --------------------------------------------------------------------------

if RUN_E4 and RUN_E5:
    HK=E5["heat_keys"]
    names=[E5["nondim"][k]["name"] for k in HK]
    peaks=[E5["nondim"][k]["u_max_ss"] for k in HK]
    means=[E5["nondim"][k]["u_mean_ss"] for k in HK]
    fig,ax=plt.subplots(1,1,figsize=(5.2,3.6)); x=np.arange(3)
    ax.bar(x-0.2,peaks,0.4,label="peak u_ss",color="#d62728")
    ax.bar(x+0.2,means,0.4,label="mean <u>_ss",color="#1f77b4")
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel("u (steady state)")
    ax.set_title("steady heating by shape (a=%.1f, q=%.0f)"%(A_COEFF,Q_SOURCE)); ax.grid(alpha=.3,axis="y"); ax.legend()
    plt.tight_layout(); plt.savefig(f"{SAVE_DIR}/K1_E5_shape_compare.png"); plt.show()

    print("\nФизический пересчёт (иллюстративные сценарии):")
    E5["phys"]=[]
    for case in PHYS_CASES:
        S=case["P_vol"]/case["rho_cp"]; pm=phys_map(case["L"],case["alpha"],S)
        row={"label":case["label"],"S":S,**pm,"geom":{}}
        print("\n[%s]"%case["label"])
        print("   alpha=%.2e м²/с, S=%.3g К/с -> t_c=%.3g с (%.2g ч), T_c=%.4g К"%(
              case["alpha"],S,pm["t_c"],pm["t_c"]/3600,pm["T_c"]))
        for k in HK:
            d=E5["nondim"][k]
            dT_peak=d["u_max_ss"]*pm["T_c"]; dT_mean=d["u_mean_ss"]*pm["T_c"]
            t95s=d["t95"]*pm["t_c"]
            row["geom"][k]={"dT_peak":dT_peak,"dT_mean":dT_mean,"t95_s":t95s}
            print("   %-8s: пик ΔT_ss=%6.1f К | средн. ΔT_ss=%6.1f К | t95=%.3g с"%(d["name"],dT_peak,dT_mean,t95s))
        E5["phys"].append(row)
    json.dump(E5,open(f"{SAVE_DIR}/e5_heating.json","w",encoding="utf-8"),indent=2,ensure_ascii=False)
    print("\n-> save_k1/e5_heating.json, save_k1/K1_E5_shape_compare.png")


# --------------------------------------------------------------------------
# Section 6. Transfer to a family of geometries: the spectrally normalized model (final K1 result)
# --------------------------------------------------------------------------

# [merged] The notebook displayed these pre-rendered figures inline through
# IPython.display; in a plain script we only report where they are.
import os
for _f in ("K1_SPEC_mastercurve.png", "K1_SPEC_extrapolation.png",
           "K1_SPEC_heating.png"):
    _p = os.path.join(SAVE_DIR, _f)
    print(("figure ready: " if os.path.exists(_p) else "figure missing: ") + _p)


# --------------------------------------------------------------------------
# Summary table for the article
# --------------------------------------------------------------------------

print("="*72); print("СВОДКА K1-ЭКСПЕРИМЕНТОВ"); print("="*72)
def _load(fn):
    p=f"{SAVE_DIR}/{fn}"
    return json.load(open(p,encoding="utf-8")) if os.path.exists(p) else None
e1=_load("e1_results.json"); e2=_load("e2_stats.json"); e3=_load("e3_results.json")
e4=_load("e4_results.json"); e4s=_load("e4_specialists.json"); cal=_load("e4_fdm_calibration.json")
e5=_load("e5_heating.json")
if e1:
    print("\n[E1] Anchor-free, куб, полный размер:")
    print("  без якорей : L2=%.4f  R2=%.6f"%(e1["anchorfree"]["metrics"]["rel_l2"],e1["anchorfree"]["metrics"]["r2"]))
    if e1.get("anchored"): print("  с якорями  : L2=%.4f (model_final.pt)"%e1["anchored"]["metrics"]["rel_l2"])
if e2:
    print("\n[E2] Статистика по сидам (128×4):")
    for arm,lbl in (("anchored","с якорями "),("anchorfree","без якорей")):
        s=e2[arm]; print("  %s: L2 = %.3f ± %.3f %%  (n=%d, разброс %.3f–%.3f)"%(
            lbl,100*s["mean"],100*s["std"],s["n"],100*s["min"],100*s["max"]))
if e3:
    print("\n[E3] Бэйзлайн при равном бюджете (%d Adam):"%e3["total_adam"])
    for k,lbl in (("B0","ванильный PINN (Adam)     "),("B1","ванильный + L-BFGS        "),("M","методика (anchor-free)   ")):
        print("  %s: L2=%.4f"%(lbl,e3[k]["metrics"]["rel_l2"]))
    print("  выигрыш методики: x%.1f (к B0), x%.1f (к B1)"%(
        e3["B0"]["metrics"]["rel_l2"]/e3["M"]["metrics"]["rel_l2"],
        e3["B1"]["metrics"]["rel_l2"]/e3["M"]["metrics"]["rel_l2"]))
if e4:
    print("\n[E4] Единая SDF-модель (%s):"%("data-assisted" if e4.get("anchor_mode") else "anchor-free"))
    for k,v in e4["unified"].items():
        print("  %-24s [обучалась] L2=%.4f  R2=%.5f"%(v["name"],v["metrics"]["rel_l2"],v["metrics"]["r2"]))
    for k,v in e4["zero_shot"].items():
        extra=" (внутр. %.4f)"%v["metrics"]["rel_l2_interior"] if "rel_l2_interior" in v["metrics"] else ""
        print("  %-24s [ZERO-SHOT] L2=%.4f%s"%(v["name"],v["metrics"]["rel_l2"],extra))
    if cal: print("  точность эталона эллипсоида (Ричардсон): ~%.2f %%"%(100*cal["ref_err_richardson"]))
if e4s and e4:
    print("\n[E4g] Специалисты vs единая:")
    for k,v in e4s.items():
        print("  %-12s спец %.4f  vs  единая %.4f"%(v["name"],v["metrics"]["rel_l2"],
              e4["unified"][k]["metrics"]["rel_l2"]))
if e5:
    print("\n[E5] Нагрев (единая модель как тепловой суррогат):")
    nd=e5["nondim"]
    print("  установившийся пик u_ss:  " + "  ".join("%s %.4f"%(nd[k]["name"],nd[k]["u_max_ss"]) for k in nd))
    print("  тепловая пост. t95:       " + "  ".join("%s %.3f"%(nd[k]["name"],nd[k]["t95"]) for k in nd))
    if e5.get("phys") and e5.get("heat_keys"):
        c=e5["phys"][-1]; hk=e5["heat_keys"]
        print("  пример (%s): пик ΔT_ss %s %.0f К / %s %.0f К"%(
              c["label"], nd[hk[0]]["name"], c["geom"][hk[0]]["dT_peak"],
              nd[hk[-1]]["name"], c["geom"][hk[-1]]["dT_peak"]))
print()
print("Файлы:", ", ".join(sorted(f for f in os.listdir(SAVE_DIR) if f.endswith((".json",".png")))))


# --------------------------------------------------------------------------
# Artifact download (Colab only)
# --------------------------------------------------------------------------

# [merged] The notebook offered a Colab download here. As a script we simply
# archive the output directory next to it.
import shutil
try:
    _arch = shutil.make_archive(os.path.join(SAVE_DIR, "..", "results_k1"),
                                "zip", SAVE_DIR)
    print("results archived to", _arch)
except Exception as _e:
    print("could not archive results:", _e)


# --------------------------------------------------------------------------
# Section 7. Spectral normalization by the first Dirichlet eigenvalue
# --------------------------------------------------------------------------

# -*- coding: utf-8 -*-
"""ИДЕЯ 2 (научная): СПЕКТРАЛЬНАЯ нормировка первым собственным числом Дирихле λ₁.
u = (q/(a·λ₁(Ω)))·t·w·N. λ₁ управляет и амплитудой (u_ss≈1.65·q/(a·λ₁)), и темпом прогрева.
Численно отношение u_ss·a·λ₁/q ≈ 1.65 у всех форм/размеров -> сеть учит почти константу.
Опц. K1_TAU=1: безразмерное время τ=a·λ₁·t на вход -> универсальная динамика (мастер-кривая).
Проверка: <1% на семействе + ЭКСТРАПОЛЯЦИЯ по размеру (формы вне обученного диапазона)."""
import os, sys, time, math, json
import numpy as np, torch

def E(k, d, cast=float):
    v = os.environ.get(k); return d if v is None else cast(v)

torch = torch; np = np; device = device; CTR = 0.5; PI = math.pi
Q = Q_SOURCE; A = A_COEFF; J01 = 2.404825558
FD_H = float(os.environ.get("K1_FDH", "1e-4"))
RUN_E4 = False
DT = torch.get_default_dtype()
tt = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=device).to(DT); tt = tt
cube0_at, cyl0_at, sph0_at = cube0_at, cyl0_at, sph0_at

# --- первое собственное число Дирихле λ₁ (аналитически по типу формы) ---
J11 = 3.831705970; JS1 = 4.493409458   # первый нуль J1 и первый нуль сферической j1
def lam_cube(): return 3*PI**2
def lam_sph(R): return (PI/R)**2
def lam_cyl(R, H): return (J01/R)**2 + (PI/H)**2
# вторые собственные числа (для спектральной щели)
def lam2_cube(): return 6*PI**2
def lam2_sph(R): return (JS1/R)**2
def lam2_cyl(R, H): return min((J11/R)**2 + (PI/H)**2, (J01/R)**2 + (2*PI/H)**2)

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
def gcube():
    gg=GeomU("куб","cube",w_cube_t,w_cube_np,cube0_at,bdry_cube_np); gg.lam1=lam_cube(); gg.lam2=lam2_cube(); return gg
def gcyl(R,H):
    wt,wnp=make_w_cyl(R,H,0.0); gg=GeomU("цил R=%.2f"%R,"c%02d"%round(R*100),wt,wnp,lambda P: cyl0_at(P,R,H),make_bdry_cyl(R,H,0.0)); gg.lam1=lam_cyl(R,H); gg.lam2=lam2_cyl(R,H); return gg
def gsph(R):
    wt,wnp=make_w_sph(R); gg=GeomU("шар R=%.2f"%R,"s%02d"%round(R*100),wt,wnp,lambda P: sph0_at(P,R),bsph(R)); gg.lam1=lam_sph(R); gg.lam2=lam2_sph(R); return gg

TRAIN=[gcube(),gcyl(0.5,1.0),gcyl(0.4,1.0),gcyl(0.3,1.0),gsph(0.5),gsph(0.42),gsph(0.35)]
EXTRA=[gsph(0.30),gsph(0.25),gsph(0.22),gcyl(0.25,1.0),gcyl(0.20,1.0),gcyl(0.5,0.7)]  # вне обученного диапазона
for gg in TRAIN+EXTRA: gg.wt.lam1=gg.lam1; gg.wt.lam2=gg.lam2

TAU=int(os.environ.get("K1_TAU","1"))    # 1: безразмерное время τ=a·λ₁·t на вход (универсальная динамика)
RISE=int(os.environ.get("K1_RISE","0"))  # 1: анзац мастер-кривой u=(q/aλ₁)(1-e^{-aλ₁t})·w·M -> темп задан аналитически
DESC=int(os.environ.get("K1_DESC","0"))  # 1: дескрипторы (V,<w>,V^1/3); 2: масштабно-инвариантные моменты (<w>,<w^2>,<w^3>) -> размер только в префакторе, форма в M
NG=3
if DESC:
    def gfeat_for(wnp, gg=None):
        rng=np.random.default_rng(0); P=rng.random((300000,4)); ins=wnp(P)>0
        V=float(ins.mean()); wv=wnp(P)[ins]
        if DESC==2:  # моменты нормированного w — инвариантны к размеру, но слабо различают формы
            return np.array([float(wv.mean()),float((wv**2).mean()),float((wv**3).mean())],dtype=np.float64)
        if DESC==3:  # СПЕКТРАЛЬНЫЕ инварианты: λ₁V^(2/3) (Фабер–Кран), щель λ₂/λ₁, ⟨w⟩ — все безразмерны
            return np.array([gg.lam1*V**(2./3.), gg.lam2/gg.lam1, float(wv.mean())],dtype=np.float64)
        return np.array([V,float(wv.mean()),V**(1./3.)],dtype=np.float64)
    for gg in TRAIN+EXTRA: gg.gf=gfeat_for(gg.wnp, gg)
    GFM=np.mean([gg.gf for gg in TRAIN],0); GFS=np.std([gg.gf for gg in TRAIN],0)+1e-9
    for gg in TRAIN+EXTRA: gg.wt.gfeat=tt(((gg.gf-GFM)/GFS).reshape(1,-1))
GWNORM=int(os.environ.get("K1_GWNORM","0"))  # 1: безразмерный градиент ∇w/√λ₁ (масштабно-инвариантен) -> ∇w не вылетает из диапазона при экстраполяции
XNORM=int(os.environ.get("K1_XNORM","0"))  # 1: полностью масштабно-инвариантный вход: координаты (x-c)*sqrt(λ₁) и время s=1-e^{-aλ₁t}
def compose_u(net,X,wt):
    w=wt(X); gw=wt.grad(X); lam=wt.lam1
    if GWNORM: gw=gw/math.sqrt(lam)                 # обезразмеренный градиент: у подобных тел одинаков при любом размере
    if XNORM:
        sl=math.sqrt(lam)
        Xin=torch.cat([(X[:,0:3]-CTR)*sl, 1.0-torch.exp(-A*lam*X[:,3:4])],1)
    else:
        Xin=X
    inp=[Xin,w,gw]
    if TAU and not RISE: inp.append(A*lam*X[:,3:4])  # τ=a·λ₁·t (несовместимо с RISE)
    if DESC: inp.append(wt.gfeat.expand(X.shape[0],-1))
    raw=net(torch.cat(inp,1))
    # временной множитель: RISE -> аналитический подъём фундаментальной моды (1-e^{-aλ₁t}); иначе t
    tf=(1.0-torch.exp(-A*lam*X[:,3:4])) if RISE else X[:,3:4]
    u=(Q/(A*lam))*tf*w*raw[:,0:1]                    # СПЕКТРАЛЬНАЯ нормировка амплитуды
    return u, raw[:,1:2], raw[:,2:3], raw[:,3:4]
# [merged] was: g[fn].__globals__["compose_u"] = compose_u -- in a
# single module the rebinding of compose_u above is already visible
# to residual_u and eval_u, so no injection is needed.
IN_DIM=8+(1 if (TAU and not RISE) else 0)+(NG if DESC else 0)

W=int(E("K1_WIDTH",128)); D=int(E("K1_DEPTH",5)); NCOL=int(E("K1_NCOL",2500))
ADAM=int(E("K1_ADAM",2000)); LB_CHUNK=int(E("K1_LBFGS_CHUNK",300)); LB_MAX=int(E("K1_LBFGS_MAXCHUNKS",20)); PAT=int(E("K1_PATIENCE",5)); LR=float(E("K1_LR",1.6e-3))
# --- [merged] smoke-test budget for the spectral model --------------------
if K1_SMOKE:
    W, D, NCOL, ADAM, LB_CHUNK, LB_MAX = 16, 2, 128, 20, 10, 1
ckpt=os.environ.get("K1_CKPT",os.path.join(SAVE_DIR, "e4_unified_spectral.pt"))
print(">>> ИДЕЯ2 спектральная %s | τ=%d RISE=%d DESC=%d ACT4=%d GWN=%d in_dim=%d | width=%d depth=%d ncol=%d Adam=%d LBFGS %dx<=%d"%(
      "u=(q/aλ₁)(1-e^{-aλ₁t})·w·M [мастер-кривая]" if RISE else "u=(q/aλ₁)·t·w·N", TAU,RISE,DESC,int(os.environ.get("K1_ACT4","0")),GWNORM,IN_DIM,W,D,NCOL,ADAM,LB_CHUNK,LB_MAX))
for gg in TRAIN: print("    %-12s λ₁=%.2f  q/(a·λ₁)=%.4f"%(gg.name,gg.lam1,Q/(A*gg.lam1)))

vals=[]
for gg in TRAIN:
    C=gg.eval_cloud(256 if K1_SMOKE else 4000,seed=321); P4=np.column_stack([C,np.random.default_rng(9).random((len(C),1))]); vals.append((gg,tt(P4),gg.ref_at(P4)))
def held():
    ms=[eval_u(net,gg,X,U)["rel_l2"] for gg,X,U in vals]; return float(np.mean(ms)),ms
def sample(): return [gg.colloc(NCOL,1.0) for gg in TRAIN]
def accum_backward(bs):
    tot=0.0
    for gg,Xc in zip(TRAIN,bs):
        e1,e2,e3,e4=residual_u(net,Xc,gg.wt,None); L=(e1**2).mean()+(e2**2).mean()+(e3**2).mean()+(e4**2).mean(); L.backward(); tot+=float(L.detach())
    return tot

torch.manual_seed(42); np.random.seed(42)
# --- ЧИСТАЯ адаптивная активация: минимальный ортогональный базис {sin,cos,tanh,gelu} + sin-init ---
ACT4=int(os.environ.get("K1_ACT4","0"))
if ACT4:
    import torch.nn.functional as F
    def mix4(self,z,k):
        a=torch.softmax(self.w[k][:4],0)  # выпуклая смесь 4 функций: sin(нечёт.осц)+cos(чёт.осц)+tanh(сат)+gelu(асим)
        return a[0]*torch.sin(z)+a[1]*torch.cos(z)+a[2]*torch.tanh(z)+a[3]*F.gelu(z)
    Net.mix=mix4
net=Net(out_dim=4,width=W,depth=D,activation="adaptive",in_dim=IN_DIM).to(device)
if ACT4:
    with torch.no_grad(): net.w.zero_(); net.w[:,0]=2.0  # sin-уклон -> старт SIREN-подобный
t0=time.time()
EVAL_ONLY=int(os.environ.get("K1_EVAL_ONLY","0"))  # 1: загрузить чекпойнт и только оценить/нарисовать
if not EVAL_ONLY:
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
        if bad>=PAT: print("  плато"); break
if os.path.exists(ckpt): net.load_state_dict(torch.load(ckpt,map_location=device))

def rel(gg,n=15000,seed=777):
    C=gg.eval_cloud(n,seed=seed); P4=np.column_stack([C,np.random.default_rng(77).random((len(C),1))])
    with torch.no_grad(): up=compose_u(net,tt(P4),gg.wt)[0].cpu().numpy().ravel()
    ur=gg.ref_at(P4).ravel(); return float(np.linalg.norm(up-ur)/np.linalg.norm(ur))
print("\n--- ОБУЧАЮЩИЕ ---")
tr=[rel(gg) for gg in TRAIN]
for gg,e in zip(TRAIN,tr): print("  %-12s rel_L2=%.4f"%(gg.name,e))
print("  средний=%.4f"%np.mean(tr))
print("--- ЭКСТРАПОЛЯЦИЯ по размеру (вне обученного диапазона) ---")
for gg in EXTRA: print("  %-12s (λ₁=%.1f) rel_L2=%.4f"%(gg.name,gg.lam1,rel(gg,256 if K1_SMOKE else 8000)))
print("чекпойнт ->",ckpt)

if int(os.environ.get("K1_FIGS","0")):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    OUT=SAVE_DIR
    def umean_curve(gg,ts,n=3000):
        C=gg.eval_cloud(n,seed=5); um=[]
        for t in ts:
            P4=np.column_stack([C,np.full(len(C),t)])
            with torch.no_grad(): u=compose_u(net,tt(P4),gg.wt)[0].cpu().numpy().ravel()
            um.append(u.mean())
        return np.array(um)
    def umax_curve(gg,ts,n=5000):
        C=gg.eval_cloud(n,seed=7); um=[]
        for t in ts:
            P4=np.column_stack([C,np.full(len(C),t)])
            with torch.no_grad(): u=compose_u(net,tt(P4),gg.wt)[0].cpu().numpy().ravel()
            um.append(u.max())
        return np.array(um)
    ts=np.linspace(0.01,1.0,45)
    # --- Рис A: мастер-кривая прогрева в τ=aλ₁t ---
    plt.figure(figsize=(7,5))
    for gg in TRAIN:
        um=umean_curve(gg,ts); plt.plot(A*gg.lam1*ts, um/um[-1], lw=1.4, label=gg.name)
    tg=np.linspace(0,6,200); plt.plot(tg,1-np.exp(-tg),"k--",lw=2,label="1-exp(-tau), fundamental mode")
    plt.xlim(0,6); plt.xlabel("tau = a*lambda1*t (dimensionless time)"); plt.ylabel("⟨u⟩(t)/⟨u⟩_ss")
    plt.title("master heating curve: all shapes collapse in tau"); plt.legend(fontsize=8); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(OUT+"/K1_SPEC_mastercurve.png",dpi=130); plt.close()
    # --- Рис B: экстраполяция по размеру (rel_L2 vs λ₁) ---
    plt.figure(figsize=(7,5))
    for pref,mk,col in [("шар","o","tab:blue"),("цил","s","tab:orange")]:
        tr=[(g.lam1,rel(g)) for g in TRAIN if g.name.startswith(pref)]
        ex=[(g.lam1,rel(g,8000)) for g in EXTRA if g.name.startswith(pref) and abs(g.lam1-43.3)>0.5]
        if tr: xs,ys=zip(*sorted(tr)); plt.plot(xs,[y*100 for y in ys],mk+"-",color=col,label=pref+" (training)")
        if ex: xs,ys=zip(*sorted(ex)); plt.plot(xs,[y*100 for y in ys],mk+"--",color=col,mfc="none",label=pref+" (extrapolation)")
    lam_max=max(g.lam1 for g in TRAIN); plt.axvspan(0,lam_max,alpha=.08,color="green")
    plt.axvline(lam_max,color="green",ls=":",lw=1); plt.text(lam_max*0.5,plt.ylim()[1]*0.9,"обучающий диапазон",ha="center",fontsize=8,color="green")
    plt.xlabel("lambda1 (first Dirichlet eigenvalue)"); plt.ylabel("relative L2, %")
    plt.title("size transfer: accuracy outside the trained lambda1"); plt.legend(fontsize=8); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(OUT+"/K1_SPEC_extrapolation.png",dpi=130); plt.close()
    # --- Рис C: нагрев u_max(t) представителей ---
    plt.figure(figsize=(7,5))
    reps=[g for g in TRAIN if g.name in ("куб","цил R=0.50","шар R=0.50")]
    for gg in reps:
        um=umax_curve(gg,ts); plt.plot(ts,um,lw=1.6,label="%s (λ₁=%.1f, t₉₅≈%.3f)"%(gg.name,gg.lam1,3/(A*gg.lam1)))
    plt.xlabel("t (dimensionless time)"); plt.ylabel("u_max(t)")
    plt.title("heating from cold: peak by shape"); plt.legend(fontsize=8); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(OUT+"/K1_SPEC_heating.png",dpi=130); plt.close()
    # --- Рис D: полевая верификация (срезы z=0.5: PINN | точный ряд | |разность|) ---
    reps2=[g for g in TRAIN if g.name in ("куб","цил R=0.50","шар R=0.50")]
    tslice=0.5; ng=140; xs=np.linspace(0,1,ng); Xg,Yg=np.meshgrid(xs,xs,indexing="ij")
    fig,axes=plt.subplots(len(reps2),3,figsize=(9.5,3.0*len(reps2)))
    for ri,gg in enumerate(reps2):
        P=np.column_stack([Xg.ravel(),Yg.ravel(),np.full(Xg.size,0.5),np.full(Xg.size,tslice)])
        mask=gg.wnp(P)>0
        with torch.no_grad(): up=compose_u(net,tt(P),gg.wt)[0].cpu().numpy().ravel()
        ur=gg.ref_at(P).ravel()
        rl=float(np.linalg.norm((up-ur)[mask])/np.linalg.norm(ur[mask]))
        UP=np.where(mask,up,np.nan).reshape(ng,ng); UR=np.where(mask,ur,np.nan).reshape(ng,ng)
        DF=np.abs(UP-UR); vmax=np.nanmax(UR)
        for ci,(D,ttl,vm) in enumerate([(UP,"PINN",vmax),(UR,"exact series",vmax),(DF,"|difference|",None)]):
            ax=axes[ri,ci]; im=ax.imshow(D.T,origin="lower",extent=[0,1,0,1],cmap="viridis",vmin=0,vmax=vm)
            ax.set_title(("%s (rel_L2=%.2f%%) — %s"%(gg.name,rl*100,ttl)) if ci==0 else ttl,fontsize=8.5)
            ax.set_xticks([]); ax.set_yticks([]); plt.colorbar(im,ax=ax,fraction=0.046,pad=0.04)
    plt.suptitle("verification on the family: slice z = 0.5, t = 0.5",fontsize=11)
    plt.tight_layout(); plt.savefig(OUT+"/K1_SPEC_field.png",dpi=130); plt.close()
    print("графики -> mastercurve, field, extrapolation, heating")

if int(os.environ.get("K1_MFIG","0")):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    OUT=SAVE_DIR
    reps=[g for g in TRAIN if g.name in ("куб","шар R=0.50","цил R=0.50")]
    ng=200; xs=np.linspace(0,1,ng); Xg,Yg=np.meshgrid(xs,xs,indexing="ij")
    fig,axes=plt.subplots(1,len(reps),figsize=(4.6*len(reps),4.6))
    for k,gg in enumerate(reps):
        P=np.column_stack([Xg.ravel(),Yg.ravel(),np.full(Xg.size,0.5),np.full(Xg.size,1.0)])
        mask=gg.wnp(P)>1e-3          # чуть внутрь, чтобы не ловить край
        w=gg.wt; X=tt(P)
        with torch.no_grad():
            ww=w(X); gw=w.grad(X); lam=w.lam1
            if GWNORM: gw=gw/math.sqrt(lam)
            inp=[X,ww,gw]
            if DESC: inp.append(w.gfeat.expand(X.shape[0],-1))
            M=net(torch.cat(inp,1))[:,0].cpu().numpy()
        Mm=np.where(mask,M,np.nan).reshape(ng,ng)
        lo,hi=np.nanpercentile(Mm,1),np.nanpercentile(Mm,99)
        ax=axes[k]; im=ax.imshow(Mm.T,origin="lower",extent=[0,1,0,1],cmap="magma")
        ax.set_title("%s\nM: %.2f to %.2f  (spread %.0f%%)"%(gg.name,lo,hi,(hi-lo)/((hi+lo)/2)*100),fontsize=10)
        ax.set_xticks([]); ax.set_yticks([]); plt.colorbar(im,ax=ax,fraction=0.046,pad=0.04)
        print("  %-12s M: min=%.3f max=%.3f среднее=%.3f"%(gg.name,np.nanmin(Mm),np.nanmax(Mm),np.nanmean(Mm)))
    plt.suptitle("dimensionless profile M(x,t) recovered by the network (slice z = 0.5, t = 1)",fontsize=11)
    plt.tight_layout(); plt.savefig(OUT+"/K1_SPEC_Mfield.png",dpi=130)
    plt.savefig(OUT+"/TEACH_Mfield.png",dpi=130); plt.close()
    print("-> K1_SPEC_Mfield.png")
