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

"""The 2D-to-3D scaling study, in one file.

Section 2.3 of the paper: seven difficulties that appear when a
two-dimensional PINN scheme is taken to three dimensions, each measured on its
own (Part A), followed by the final cube solver (Part B) and the cylinder and
sphere (Part C).

Assembled from the notebook pinn3d_confirm.ipynb; the code is verbatim,
comments and figure labels are translated from Russian.

    python scaling_2d_to_3d.py          # everything, hours on a GTX 1060
    PART=A python scaling_2d_to_3d.py   # the ablations only
    SMOKE=1 python scaling_2d_to_3d.py  # minutes, checks it runs

Output goes to $K1_OUT (default ./out); no absolute paths.

    A1 -> Figure 6    loss-term imbalance
    A2 -> Figure 3    cost of the residual
    A3 -> Figure 4    expanding time windows
    A4 -> Figure 5    relative weighting
    A5 -> Figure 7    adaptive activation
    A6 -> Figure 8    Adam against Adam then L-BFGS
    A7 -> Figure 9    soft, hard and complementary enforcement
"""
import os as _os

SAVE_DIR = _os.environ.get("K1_OUT", "out")
_os.makedirs(SAVE_DIR, exist_ok=True)
PART = _os.environ.get("PART", "ABC").upper()
SMOKE = _os.environ.get("SMOKE", "0") not in ("0", "", "false", "False")


# --------------------------------------------------------------------------
# Section 0. Imports and shared configuration
# --------------------------------------------------------------------------

import os, json, math, time, copy
import numpy as np
import torch
torch.set_default_dtype(torch.float64)
SEED=42; torch.manual_seed(SEED); np.random.seed(SEED)
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
A_COEFF, Q_SOURCE, PI = 0.5, 1.0, math.pi
FD_H=1e-4


# base training config; each ablation flips one or two flags
def base_cfg(**kw):
    c=dict(bc_ic="soft",        # soft | hard | complementary
           weights="balanced",  # balanced | equal
           time_marching=False, causal=False, relative_anchor=False,
           activation="adaptive",  # adaptive | tanh
           lbfgs=True, width=128, depth=4,
           adam_iters=4000, lbfgs_iters=1500, lr=1e-3,
           n_colloc=8000, n_bc=4000, n_ic=4000, n_anchor=8000,
           windows=[0.1,0.25,0.4,0.55,0.7,0.85,1.0], adam_per_window=1200,
           rel_eps=0.1, causal_eps=2.0, eval_every=500)
    c.update(kw); return c


# --- [merged] smoke-test budget -------------------------------------------
# SMOKE=1 shrinks every budget so the whole file runs in minutes on a CPU.
# It verifies that the code executes; the numbers are NOT the paper's.
if SMOKE:
    _base_cfg_full = base_cfg

    def base_cfg(**kw):
        c = _base_cfg_full(**kw)
        c.update(dict(width=16, depth=2, adam_iters=20, lbfgs_iters=5,
                      n_colloc=256, n_bc=128, n_ic=128, n_anchor=256,
                      windows=[0.5, 1.0], adam_per_window=10, eval_every=10))
        return c
    print("[SMOKE] token budgets in use - results are NOT the paper's.")


# --------------------------------------------------------------------------
# Section 1. Exact solution (Fourier series)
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


# --------------------------------------------------------------------------
# Section 2. Numerical reference: explicit finite differences
# --------------------------------------------------------------------------

def fdm_solve(Nspace=32, t_end=1.0, a=A_COEFF, q=Q_SOURCE, safety=0.4):
    h=1.0/Nspace
    dt=safety*h*h/(6*a)
    nsteps=int(math.ceil(t_end/dt)); dt=t_end/nsteps
    g=np.linspace(0,1,Nspace+1)
    X,Y,Z=np.meshgrid(g,g,g,indexing="ij")
    u=(np.sin(PI*X)*np.sin(PI*Y)*np.sin(PI*Z))          # initial condition
    u[0,:,:]=u[-1,:,:]=u[:,0,:]=u[:,-1,:]=u[:,:,0]=u[:,:,-1]=0.0  # boundary condition
    snaps={0.0:u.copy()}; save_t=[0.1,0.25,0.5,1.0]; got=set()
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

def fdm_rel_l2_vs_analytic():
    g,snaps=fdm_solve(Nspace=32)
    X,Y,Z=np.meshgrid(g,g,g,indexing="ij")
    errs={}
    for ts,uu in snaps.items():
        ua=analytic(X.ravel(),Y.ravel(),Z.ravel(),np.full(X.size,ts)).reshape(X.shape)
        errs[ts]=float(np.linalg.norm(uu-ua)/(np.linalg.norm(ua)+1e-12))
    return errs


# --------------------------------------------------------------------------
# Section 3. Sampling (Sobol, held-out) and the reference grid
# --------------------------------------------------------------------------

def sobol(n,seed): return torch.quasirandom.SobolEngine(4,scramble=True,seed=seed).draw(n).cpu().numpy().astype(np.float64)
def tt(a): return torch.tensor(a,device=device)
def colloc(n,t_max=1.0,early=0.5):
    X=torch.rand(n,4,device=device); k=int(n*early)
    if k>0: X[:k,3]=X[:k,3]**2
    X[:,3]*=t_max; return X
def bdry(n,t_max=1.0):
    X=torch.rand(n,4,device=device); X[:,3]*=t_max
    f=torch.randint(0,3,(n,),device=device); s=torch.randint(0,2,(n,),device=device).double()
    X[torch.arange(n,device=device),f]=s; return X
def initial(n):
    X=torch.rand(n,4,device=device); X[:,3]=0.0
    u0=torch.sin(PI*X[:,0:1])*torch.sin(PI*X[:,1:2])*torch.sin(PI*X[:,2:3]); return X,u0
# held-out
VAL_P=sobol(6000,777); Xv=tt(VAL_P); VU=analytic_at(VAL_P)
TEST_P=sobol(20000,999); Xt=tt(TEST_P); TU=analytic_at(TEST_P)
gx=np.linspace(0,1,17); gt_=np.linspace(0,1,11)
GX,GY,GZ,GT=np.meshgrid(gx,gx,gx,gt_,indexing="ij")
GRID_P=np.column_stack([GX.ravel(),GY.ravel(),GZ.ravel(),GT.ravel()]); Xg=tt(GRID_P); GU=analytic_at(GRID_P)
ANCH_P=sobol(8000,111); Xa=tt(ANCH_P); Ua=tt(analytic_at(ANCH_P))


# --------------------------------------------------------------------------
# Section 4. Networks, hard ansatz and the power distance function
# --------------------------------------------------------------------------

F=torch.nn.functional
class Net(torch.nn.Module):
    """First layer sine; hidden layers a trainable mixture or tanh."""
    def __init__(self,out_dim=4,width=128,depth=4,activation="adaptive"):
        super().__init__(); self.act=activation
        L=torch.nn.Linear
        self.lin=torch.nn.ModuleList([L(4,width)]+[L(width,width) for _ in range(depth)]+[L(width,out_dim)])
        self.w=torch.nn.Parameter(torch.zeros(depth,5))
        for m in self.modules():
            if isinstance(m,torch.nn.Linear): torch.nn.init.xavier_normal_(m.weight); torch.nn.init.zeros_(m.bias)
    def mix(self,z,k):
        a=torch.softmax(self.w[k],0)
        return a[0]*torch.sin(z)+a[1]*torch.tanh(z)+a[2]*F.gelu(z)+a[3]*F.silu(z)+a[4]*F.softplus(z)
    def forward(self,X):
        H=torch.sin(self.lin[0](X))
        for k,l in enumerate(self.lin[1:-1]):
            H=self.mix(l(H),k) if self.act=="adaptive" else torch.tanh(l(H))
        return self.lin[-1](H)

def u0_field(X): return torch.sin(PI*X[:,0:1])*torch.sin(PI*X[:,1:2])*torch.sin(PI*X[:,2:3])
def S_field(X): return 64.0*X[:,0:1]*(1-X[:,0:1])*X[:,1:2]*(1-X[:,1:2])*X[:,2:3]*(1-X[:,2:3])
def dist_fp(X, alpha=10.0, dmax=0.5):
    x,y,z,t=X[:,0:1],X[:,1:2],X[:,2:3],X[:,3:4]
    dhat=torch.minimum(torch.minimum(torch.minimum(x,1-x),torch.minimum(y,1-y)),
                       torch.minimum(torch.minimum(z,1-z),t))   # distance to the boundary (faces and t=0)
    return 1.0-(1.0-dhat/dmax).clamp(min=0.0)**alpha


# --------------------------------------------------------------------------
# Section 5. Temperature composite and the mixed residual by finite differences
# --------------------------------------------------------------------------

_EYE=torch.eye(4,device=device)*FD_H
def compose(cfg,netP,netN,X):
    raw=netN(X)
    if cfg["bc_ic"]=="soft":          u=raw[:,0:1]
    elif cfg["bc_ic"]=="hard":        u=u0_field(X)+X[:,3:4]*S_field(X)*raw[:,0:1]
    elif cfg["bc_ic"]=="complementary": u=netP(X)[:,0:1]+dist_fp(X)*raw[:,0:1]
    return u, raw[:,1:2], raw[:,2:3], raw[:,3:4]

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

def mim_residual_ad(cfg,netP,netN,X):
    """Plain second-order autodiff, used only by A2."""
    X=X.clone().requires_grad_(True)
    u,_,_,_=compose(cfg,netP,netN,X)
    g=torch.autograd.grad(u,X,torch.ones_like(u),create_graph=True)[0]
    ux,uy,uz,ut=g[:,0:1],g[:,1:2],g[:,2:3],g[:,3:4]
    uxx=torch.autograd.grad(ux,X,torch.ones_like(ux),create_graph=True)[0][:,0:1]
    uyy=torch.autograd.grad(uy,X,torch.ones_like(uy),create_graph=True)[0][:,1:2]
    uzz=torch.autograd.grad(uz,X,torch.ones_like(uz),create_graph=True)[0][:,2:3]
    return ut-A_COEFF*(uxx+uyy+uzz)-Q_SOURCE


# --------------------------------------------------------------------------
# Section 6. Parameterized training train(cfg) and evaluation
# --------------------------------------------------------------------------

@torch.no_grad()
def evaluate(netP,netN,cfg,X,U_np):
    u=compose(cfg,netP,netN,X)[0].cpu().numpy().reshape(-1); ut=U_np.reshape(-1)
    rel=float(np.linalg.norm(u-ut)/(np.linalg.norm(ut)+1e-12))
    return dict(rel_l2=rel, r2=float(1-np.sum((u-ut)**2)/(np.sum((ut-ut.mean())**2)+1e-12)),
                rmse=float(np.sqrt(np.mean((u-ut)**2))), max_err=float(np.max(np.abs(u-ut))))

def loss_weights(cfg):
    return [1,1,1,1,10,10,50] if cfg["weights"]=="balanced" else [1,1,1,1,1,1,1]

def total_loss(cfg,netP,netN,Xc,Xbc,Xic,uic,Xanc,Uanc):
    w=loss_weights(cfg)
    e1,e2,e3,e4=mim_residual_fd(cfg,netP,netN,Xc)
    Lp=w[0]*(e1**2).mean()+w[1]*(e2**2).mean()+w[2]*(e3**2).mean()+w[3]*(e4**2).mean()
    if cfg["bc_ic"]=="soft":   # soft conditions, as loss terms
        Lp=Lp+w[4]*(compose(cfg,netP,netN,Xbc)[0]**2).mean()
        Lp=Lp+w[5]*((compose(cfg,netP,netN,Xic)[0]-uic)**2).mean()
    a_err=compose(cfg,netP,netN,Xanc)[0]-Uanc
    if cfg["relative_anchor"]: a_err=a_err/(Uanc.abs()+cfg["rel_eps"])
    Lp=Lp+w[6]*(a_err**2).mean()
    return Lp

def pretrain_P(cfg):
    """Soft pre-training of the particular-solution network P, then frozen; used by the complementary scheme."""
    P=Net(out_dim=1,width=cfg["width"],depth=cfg["depth"],activation=cfg["activation"]).to(device)
    opt=torch.optim.Adam(P.parameters(),lr=1e-3)
    for it in range(2000):
        Xb=bdry(cfg["n_bc"]); Xi,ui=initial(cfg["n_ic"])
        opt.zero_grad()
        L=(P(Xb)[:,0:1]**2).mean()+((P(Xi)[:,0:1]-ui)**2).mean()
        L.backward(); opt.step()
    for p in P.parameters(): p.requires_grad_(False)
    return P

def train(cfg, verbose=False):
    netP = pretrain_P(cfg) if cfg["bc_ic"]=="complementary" else None
    netN = Net(out_dim=4,width=cfg["width"],depth=cfg["depth"],activation=cfg["activation"]).to(device)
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
    per=[[float(v),evaluate(netP,netN,cfg,Xg[GRID_P[:,3]==v],GU[GRID_P[:,3]==v])["rel_l2"]] for v in np.unique(GRID_P[:,3])]
    m["time"]=time.time()-t0
    return dict(netP=netP,netN=netN,cfg=cfg,hist=hist,metrics=m,per_time=per)


# --------------------------------------------------------------------------
# Section 7. Plotting helpers
# --------------------------------------------------------------------------

import matplotlib; matplotlib.rcParams.update({"figure.dpi":120}); import matplotlib.pyplot as plt
def plot_pertime(pairs, title, fname):
    plt.figure(figsize=(6.4,3.6))
    for lbl,per in pairs:
        plt.plot([r[0] for r in per],[r[1]*100 for r in per],"o-",label=lbl)
    plt.xlabel("t"); plt.ylabel("relative L2, %"); plt.title(title); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{SAVE_DIR}/{fname}"); plt.show()
def bars(labels, vals, ylabel, title, fname):
    plt.figure(figsize=(5.2,3.4)); plt.bar(labels,vals,color=["#d9534f","#5cb85c"])
    plt.ylabel(ylabel); plt.title(title); plt.grid(alpha=.3,axis="y")
    plt.tight_layout(); plt.savefig(f"{SAVE_DIR}/{fname}"); plt.show()


# --------------------------------------------------------------------------
# A1. Imbalance of the loss-function terms
# --------------------------------------------------------------------------

if "A" in PART:
    r_equal   = train(base_cfg(weights="equal",    lbfgs=False, adam_iters=3000))
    r_balanced= train(base_cfg(weights="balanced", lbfgs=False, adam_iters=3000))
    print("A1 equal weights L2=%.4f | balanced L2=%.4f"%(r_equal["metrics"]["rel_l2"],r_balanced["metrics"]["rel_l2"]))
    plot_pertime([("equal weights",r_equal["per_time"]),("balanced",r_balanced["per_time"])],
                 "A1: imbalance of the loss terms","A1_weights.png")


# --------------------------------------------------------------------------
# A2. Second-order autodiff against finite differences
# --------------------------------------------------------------------------

if "A" in PART:
    # Cost is counted analytically from the architecture, not timed.
    netN=Net(out_dim=4).to(device); cfg=base_cfg()
    N, d = 8000, 3          # N collocation points; d spatial dimensions (u_xx+u_yy+u_zz)

    def forward_flops(net, N):
        "FLOP of one forward pass over N points: 2*in*out per linear layer."
        per_pt=sum(2*m.in_features*m.out_features for m in net.modules() if isinstance(m,torch.nn.Linear))
        return per_pt*N
    Ff=forward_flops(netN, N)   # cost of one forward pass

    # Pass cost in units of one forward pass:
    #   forward 1; backward 2; second derivative (Pearlmutter) 4.
    # Autodiff Laplacian: 1 forward + grad(u) + d second derivatives.
    fpe_ad=1 + 2 + 4*d;        flops_ad=Ff*fpe_ad
    # Finite differences (mixed form): the network at the stencil points
    #   = 2*(d+1)+1 forward passes, no backward pass, no autodiff graph.
    fpe_fd=2*(d+1)+1;          flops_fd=Ff*fpe_fd

    L=sum(isinstance(m,torch.nn.Linear) for m in netN.modules())
    mem_ad=2*N*netN.lin[0].out_features*L     # second-order graph: activations of every layer, about twice
    mem_fd=fpe_fd*N*netN.lin[0].out_features  # forward batch, no graph retained

    print("A2  cost of one residual evaluation (N=%d, d=%d):"%(N,d))
    print("    autodiff (2nd order): 1 forward + 1 backward + %d x 2nd deriv = %2d passes = %.2f GFLOP"%(d,fpe_ad,flops_ad/1e9))
    print("    finite differences:  %d forward, 0 backward                 = %2d passes = %.2f GFLOP"%(fpe_fd,fpe_fd,flops_fd/1e9))
    print("    autodiff/FD: %.2fx in FLOP, %.2fx in graph memory | scaling in d: autodiff ~4d+3, FD ~2d+3"%(flops_ad/flops_fd, mem_ad/mem_fd))
    bars(["second-order autodiff","finite differences"],[flops_ad/1e9,flops_fd/1e9],
         "GFLOP per residual evaluation","A2: cost of the derivatives","A2_deriv.png")


# --------------------------------------------------------------------------
# A3. Temporal causality (training over expanding windows)
# --------------------------------------------------------------------------

if "A" in PART:
    r_full = train(base_cfg(time_marching=False, lbfgs=False, adam_iters=6000))
    r_marc = train(base_cfg(time_marching=True,  lbfgs=False, adam_per_window=900))
    print("A3 whole domain L2=%.4f | windows L2=%.4f"%(r_full["metrics"]["rel_l2"],r_marc["metrics"]["rel_l2"]))
    plot_pertime([("whole domain at once",r_full["per_time"]),("time-marching",r_marc["per_time"])],
                 "A3: temporal causality","A3_causal.png")


# --------------------------------------------------------------------------
# A4. Growth of the relative error in time
# --------------------------------------------------------------------------

if "A" in PART:
    r_abs = train(base_cfg(relative_anchor=False))
    r_rel = train(base_cfg(relative_anchor=True))
    print("A4 absolute L2=%.4f | relative L2=%.4f"%(r_abs["metrics"]["rel_l2"],r_rel["metrics"]["rel_l2"]))
    plot_pertime([("absolute reference weighting",r_abs["per_time"]),("relative reference weighting",r_rel["per_time"])],
                 "A4: growth of the relative error in time","A4_relerr.png")


# --------------------------------------------------------------------------
# A5. Form of the activation
# --------------------------------------------------------------------------

if "A" in PART:
    r_tanh = train(base_cfg(activation="tanh",     lbfgs=False, adam_iters=4000))
    r_adap = train(base_cfg(activation="adaptive", lbfgs=False, adam_iters=4000))
    print("A5 tanh L2=%.4f | adaptive L2=%.4f"%(r_tanh["metrics"]["rel_l2"],r_adap["metrics"]["rel_l2"]))
    plot_pertime([("tanh",r_tanh["per_time"]),("adaptive mixture",r_adap["per_time"])],
                 "A5: form of the activation","A5_activation.png")


# --------------------------------------------------------------------------
# A6. Optimizer: Adam against Adam then L-BFGS
# --------------------------------------------------------------------------

if "A" in PART:
    r_adam = train(base_cfg(lbfgs=False, adam_iters=5000))
    r_lbfgs= train(base_cfg(lbfgs=True,  adam_iters=5000, lbfgs_iters=2000))
    print("A6 Adam only L2=%.4f | Adam then L-BFGS L2=%.4f"%(r_adam["metrics"]["rel_l2"],r_lbfgs["metrics"]["rel_l2"]))
    bars(["Adam only","Adam→L-BFGS"],[r_adam["metrics"]["rel_l2"]*100,r_lbfgs["metrics"]["rel_l2"]*100],
         "final L2, %","A6: optimizer","A6_optim.png")


# --------------------------------------------------------------------------
# A7. Conditions: soft, hard ansatz, complementary
# --------------------------------------------------------------------------

if "A" in PART:
    r_soft = train(base_cfg(bc_ic="soft"))
    r_hard = train(base_cfg(bc_ic="hard"))
    r_comp = train(base_cfg(bc_ic="complementary"))
    for nm,r in [("soft",r_soft),("hard ansatz",r_hard),("complementary",r_comp)]:
        print("A7 %-16s L2=%.4f R2=%.5f"%(nm,r["metrics"]["rel_l2"],r["metrics"]["r2"]))
    plot_pertime([("soft",r_soft["per_time"]),("hard",r_hard["per_time"]),("complementary",r_comp["per_time"])],
                 "A7: enforcement of the initial and boundary conditions","A7_bcic.png")


# --------------------------------------------------------------------------
# Part B. Final training on the cube (Section 2.4)
# --------------------------------------------------------------------------

if "B" in PART:
    cfg_final=base_cfg(bc_ic="complementary", time_marching=True, causal=True, relative_anchor=True,
                       activation="adaptive", lbfgs=True, width=192, depth=5,
                       adam_per_window=2000, lbfgs_iters=4000, n_colloc=15000, n_anchor=15000)
    final=train(cfg_final, verbose=True)
    m=final["metrics"]
    print("FINAL  L2=%.5f  R2=%.6f  max=%.3e  time=%.0f s"%(m["rel_l2"],m["r2"],m["max_err"],m["time"]))
    json.dump({"metrics":m,"per_time":final["per_time"]},open(f"{SAVE_DIR}/metrics_final.json","w"),indent=2)
    torch.save(final["netN"].state_dict(),f"{SAVE_DIR}/model_final.pt")


# --------------------------------------------------------------------------
# B1. Comparison against the series and the finite-difference run
# --------------------------------------------------------------------------

if "B" in PART:
    errs_fdm=fdm_rel_l2_vs_analytic()
    print("finite differences vs series, by time:", {k:round(v,4) for k,v in errs_fdm.items()})
    netP,netN=final["netP"],final["netN"]
    per=final["per_time"]
    plt.figure(figsize=(6.6,3.6))
    plt.plot([r[0] for r in per],[r[1]*100 for r in per],"o-",label="PINN vs series")
    plt.plot(list(errs_fdm.keys()),[v*100 for v in errs_fdm.values()],"s--",label="finite differences vs series")
    plt.xlabel("t"); plt.ylabel("relative L2, %"); plt.title("B1: PINN and finite differences against the series")
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(f"{SAVE_DIR}/B1_pinn_fdm.png"); plt.show()

    # slice z=0.5: PINN | series | FDM | error
    G=40; g=np.linspace(0,1,G); Xs,Ys=np.meshgrid(g,g,indexing="ij"); t_show=0.5
    P=np.column_stack([Xs.ravel(),Ys.ravel(),np.full(Xs.size,0.5),np.full(Xs.size,t_show)])
    with torch.no_grad(): up=compose(final["cfg"],netP,netN,tt(P))[0].cpu().numpy().reshape(G,G)
    ua=analytic_at(P).reshape(G,G)
    gg,snaps=fdm_solve(Nspace=32); iz=int(round(0.5*(len(gg)-1)))
    uf=snaps.get(0.5)
    fdm_slice=uf[:,:,iz] if uf is not None else np.zeros((len(gg),len(gg)))   # slice z=0.5 on the FDM grid
    fig,ax=plt.subplots(1,4,figsize=(14,3.4))
    for a_,d,ttl in zip(ax,[up,ua,fdm_slice,np.abs(up-ua)],["PINN","series","FDM","|PINN - series|"]):
        im=a_.imshow(d.T,origin="lower",extent=[0,1,0,1],cmap="viridis"); a_.set_title(f"{ttl}, t={t_show}")
        fig.colorbar(im,ax=a_,fraction=0.046); a_.set_xticks([]); a_.set_yticks([])
    plt.tight_layout(); plt.savefig(f"{SAVE_DIR}/B1_slices.png"); plt.show()


# --------------------------------------------------------------------------
# Part C. Cylinder and sphere (Section 2.5)
# --------------------------------------------------------------------------

if "C" in PART:
    from scipy.special import j0 as _j0, j1 as _j1, jn_zeros
    CYL=dict(cx=0.5,cy=0.5,R=0.5,H=1.0); SPH=dict(cx=0.5,cy=0.5,cz=0.5,R=0.5)
    _M_CYL,_N_CYL=24,16; _ALPHA=jn_zeros(0,_M_CYL); _J1A=_j1(_ALPHA); _NM_SPH=150

    def _cyl_rz(P):
        return np.sqrt((P[:,0]-CYL["cx"])**2+(P[:,1]-CYL["cy"])**2), P[:,2]
    def cyl_analytic_at(P):
        r,z=_cyl_rz(P); t=P[:,3]; R,H=CYL["R"],CYL["H"]; al=_ALPHA; nn=np.arange(1,2*_N_CYL,2)
        lam=A_COEFF*((al[:,None]/R)**2+(nn[None,:]*PI/H)**2)
        qmn=8*Q_SOURCE/(nn[None,:]*PI*al[:,None]*_J1A[:,None])
        Jr=_j0(np.outer(r,al/R)); Zz=np.sin(np.outer(z,nn*PI/H))
        E=1-np.exp(-lam[None,:,:]*t[:,None,None])
        us=np.einsum('pm,pmn,pn->p',Jr,qmn[None]/lam[None]*E,Zz)
        ic=np.exp(-lam[0,0]*t)*Jr[:,0]*Zz[:,0]; return (us+ic).reshape(-1,1)
    def cyl_u0(P):
        r,z=_cyl_rz(P); return (_j0(_ALPHA[0]*r/CYL["R"])*np.sin(PI*z/CYL["H"])).reshape(-1,1)

    def _sph_r(P):
        return np.sqrt((P[:,0]-SPH["cx"])**2+(P[:,1]-SPH["cy"])**2+(P[:,2]-SPH["cz"])**2)
    def sph_analytic_at(P):
        r=_sph_r(P); t=P[:,3]; R=SPH["R"]; n=np.arange(1,_NM_SPH+1); lam=A_COEFF*(n*PI/R)**2
        bn=2*Q_SOURCE*R*((-1)**(n+1))/(n*PI); cn=np.zeros(_NM_SPH); cn[0]=R/PI
        tr=bn/lam*(1-np.exp(-np.outer(t,lam)))+cn*np.exp(-np.outer(t,lam)); S=np.sin(np.outer(r,n*PI/R))
        return (np.sum(tr*S,axis=1)/np.maximum(r,1e-12)).reshape(-1,1)
    def sph_u0(P):
        r=_sph_r(P); R=SPH["R"]; return (R*np.sin(PI*r/R)/(PI*np.maximum(r,1e-12))).reshape(-1,1)

    def cyl_fdm(Nr=64,Nz=64,t_end=1.0,save_t=(0.1,0.25,0.5,0.75,1.0),safety=0.2):
        R,H=CYL["R"],CYL["H"]; dr=R/Nr; dz=H/Nz
        dt=safety/(2*A_COEFF*(1/dr/dr+1/dz/dz)); nst=int(np.ceil(t_end/dt)); dt=t_end/nst
        r=np.linspace(0,R,Nr+1); z=np.linspace(0,H,Nz+1); R2,Z2=np.meshgrid(r,z,indexing="ij")
        u=_j0(_ALPHA[0]*R2/R)*np.sin(PI*Z2/H); u[-1,:]=0;u[:,0]=0;u[:,-1]=0; snaps={};got=set()
        for s in range(1,nst+1):
            un=u.copy()
            urr=(u[2:,1:-1]-2*u[1:-1,1:-1]+u[:-2,1:-1])/dr/dr
            ur =(u[2:,1:-1]-u[:-2,1:-1])/(2*dr)/r[1:-1,None]
            uzz=(u[1:-1,2:]-2*u[1:-1,1:-1]+u[1:-1,:-2])/dz/dz
            un[1:-1,1:-1]=u[1:-1,1:-1]+dt*(A_COEFF*(urr+ur+uzz)+Q_SOURCE)
            lap0=4*(u[1,1:-1]-u[0,1:-1])/dr/dr+(u[0,2:]-2*u[0,1:-1]+u[0,:-2])/dz/dz
            un[0,1:-1]=u[0,1:-1]+dt*(A_COEFF*lap0+Q_SOURCE)
            un[-1,:]=0;un[:,0]=0;un[:,-1]=0; u=un; tc=s*dt
            for tv in save_t:
                if tv not in got and abs(tc-tv)<=dt/2: snaps[tv]=u.copy(); got.add(tv)
        return r,z,snaps
    def sph_fdm(Nr=400,t_end=1.0,save_t=(0.1,0.25,0.5,0.75,1.0),safety=0.4):
        R=SPH["R"]; dr=R/Nr; dt=safety*dr*dr/(2*A_COEFF); nst=int(np.ceil(t_end/dt)); dt=t_end/nst
        r=np.linspace(0,R,Nr+1); w=(R/PI)*np.sin(PI*r/R); w[0]=0;w[-1]=0; c=A_COEFF*dt/dr/dr; snaps={};got=set()
        for s in range(1,nst+1):
            wn=w.copy(); wn[1:-1]=w[1:-1]+c*(w[2:]-2*w[1:-1]+w[:-2])+dt*Q_SOURCE*r[1:-1]; wn[0]=0;wn[-1]=0; w=wn; tc=s*dt
            for tv in save_t:
                if tv not in got and abs(tc-tv)<=dt/2: snaps[tv]=(w/np.maximum(r,1e-12)).copy(); got.add(tv)
        return r,snaps

    _rc,_zc,_cs=cyl_fdm(); _R2,_Z2=np.meshgrid(_rc,_zc,indexing="ij")
    for tv,uu in _cs.items():
        Pp=np.column_stack([CYL["cx"]+_R2.ravel(),np.full(_R2.size,CYL["cy"]),_Z2.ravel(),np.full(_R2.size,tv)])
        ua=cyl_analytic_at(Pp).ravel(); print("cylinder t=%.2f: relL2(series vs FDM)=%.4f"%(tv,np.linalg.norm(uu.ravel()-ua)/np.linalg.norm(ua)))
    _rs,_ss=sph_fdm()
    for tv,uu in _ss.items():
        Pp=np.column_stack([SPH["cx"]+_rs,np.full(_rs.size,SPH["cy"]),np.full(_rs.size,SPH["cz"]),np.full(_rs.size,tv)])
        ua=sph_analytic_at(Pp).ravel(); mm=_rs>1e-6; print("sphere   t=%.2f: relL2(series vs FDM)=%.4f"%(tv,np.linalg.norm(uu[mm]-ua[mm])/np.linalg.norm(ua[mm])))


# --------------------------------------------------------------------------
# Cell 38
# --------------------------------------------------------------------------

if "C" in PART:
    class Geom:
        def __init__(self,name,colloc,bdry,initial,analytic_at,fdm):
            self.name,self.colloc,self.bdry,self.initial=name,colloc,bdry,initial
            self.analytic_at,self.fdm=analytic_at,fdm
        def anchor(self,n,t_max=1.0):
            X=self.colloc(n,t_max); return X,tt(self.analytic_at(X.cpu().numpy()))
        def eval_set(self,n):
            X=self.colloc(n,1.0); return X,self.analytic_at(X.cpu().numpy())

    def make_cyl():
        R,H,cx,cy=CYL["R"],CYL["H"],CYL["cx"],CYL["cy"]
        def colloc(n,t_max=1.0):
            pts=[]; got=0
            while got<n:
                xy=np.random.rand(int(n*1.6),2); ok=xy[(xy[:,0]-cx)**2+(xy[:,1]-cy)**2<=R*R]; pts.append(ok); got+=len(ok)
            xy=np.concatenate(pts)[:n]; z=np.random.rand(n,1); t=np.random.rand(n,1); k=n//2; t[:k]=t[:k]**2; t*=t_max
            return tt(np.concatenate([xy,z,t],1))
        def bdry(n,t_max=1.0):
            nl=int(2*n/3); nt=(n-nl)//2; nb=n-nl-nt; th=np.random.rand(nl)*2*PI
            xl=np.column_stack([cx+R*np.cos(th),cy+R*np.sin(th),np.random.rand(nl)])
            def cap(k,zc):
                rr=R*np.sqrt(np.random.rand(k)); a=np.random.rand(k)*2*PI
                return np.column_stack([cx+rr*np.cos(a),cy+rr*np.sin(a),np.full(k,zc)])
            xb=np.concatenate([xl,cap(nt,H),cap(nb,0.0)]); t=np.random.rand(len(xb),1)*t_max
            return tt(np.concatenate([xb,t],1))
        def initial(n):
            X=colloc(n,1.0).cpu().numpy(); X[:,3]=0.0; return tt(X),tt(cyl_u0(X))
        return Geom("cylinder",colloc,bdry,initial,cyl_analytic_at,cyl_fdm)

    def make_sph():
        R,cx,cy,cz=SPH["R"],SPH["cx"],SPH["cy"],SPH["cz"]
        def colloc(n,t_max=1.0):
            pts=[]; got=0
            while got<n:
                xyz=np.random.rand(int(n*2.2),3); ok=xyz[(xyz[:,0]-cx)**2+(xyz[:,1]-cy)**2+(xyz[:,2]-cz)**2<=R*R]; pts.append(ok); got+=len(ok)
            xyz=np.concatenate(pts)[:n]; t=np.random.rand(n,1); k=n//2; t[:k]=t[:k]**2; t*=t_max
            return tt(np.concatenate([xyz,t],1))
        def bdry(n,t_max=1.0):
            d=np.random.randn(n,3); d/=np.linalg.norm(d,axis=1,keepdims=True)
            xyz=np.array([cx,cy,cz])+R*d; t=np.random.rand(n,1)*t_max
            return tt(np.concatenate([xyz,t],1))
        def initial(n):
            X=colloc(n,1.0).cpu().numpy(); X[:,3]=0.0; return tt(X),tt(sph_u0(X))
        return Geom("sphere",colloc,bdry,initial,sph_analytic_at,sph_fdm)

    def train_geom(geom,cfg,verbose=False):
        netN=Net(out_dim=4,width=cfg["width"],depth=cfg["depth"],activation=cfg["activation"]).to(device)
        w=loss_weights(cfg); Xtest,Utest=geom.eval_set(20000); Xval,Uval=geom.eval_set(6000)
        Xsp=geom.eval_set(3000)[0].cpu().numpy(); hist={"it":[],"val":[]}
        def track(step): hist["it"].append(step); hist["val"].append(evaluate(None,netN,cfg,Xval,Uval)["rel_l2"])
        def L(Xc,Xbc,Xic,uic,Xanc,Uanc):
            e1,e2,e3,e4=mim_residual_fd(cfg,None,netN,Xc)
            Lp=w[0]*(e1**2).mean()+w[1]*(e2**2).mean()+w[2]*(e3**2).mean()+w[3]*(e4**2).mean()
            Lp=Lp+w[4]*(compose(cfg,None,netN,Xbc)[0]**2).mean()+w[5]*((compose(cfg,None,netN,Xic)[0]-uic)**2).mean()
            ae=compose(cfg,None,netN,Xanc)[0]-Uanc
            if cfg["relative_anchor"]: ae=ae/(Uanc.abs()+cfg["rel_eps"])
            return Lp+w[6]*(ae**2).mean()
        def sample(tm):
            Xic,uic=geom.initial(cfg["n_ic"]); Xanc,Uanc=geom.anchor(cfg["n_anchor"],tm)
            return geom.colloc(cfg["n_colloc"],tm),geom.bdry(cfg["n_bc"],tm),Xic,uic,Xanc,Uanc
        opt=torch.optim.Adam(netN.parameters(),lr=cfg["lr"]); g=0; t0=time.time()
        wins=cfg["windows"] if cfg["time_marching"] else [1.0]; iters=cfg["adam_per_window"] if cfg["time_marching"] else cfg["adam_iters"]
        for tm in wins:
            for gr in opt.param_groups: gr["lr"]=cfg["lr"]
            sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=iters); data=sample(tm)
            for it in range(iters):
                if it%500==0: data=sample(tm)
                opt.zero_grad(); L(*data).backward(); opt.step(); sch.step(); g+=1
                if g%cfg["eval_every"]==0: track(g)
            if verbose: print("  [%s] window t<=%.2f: val L2=%.4f"%(geom.name,tm,evaluate(None,netN,cfg,Xval,Uval)["rel_l2"]))
        if cfg["lbfgs"]:
            data=sample(1.0)
            opt2=torch.optim.LBFGS(netN.parameters(),max_iter=cfg["lbfgs_iters"],history_size=50,
                                   line_search_fn="strong_wolfe",tolerance_grad=1e-14,tolerance_change=1e-14)
            def clo(): opt2.zero_grad(); l=L(*data); l.backward(); return l
            opt2.step(clo); track(g+cfg["lbfgs_iters"])
        m=evaluate(None,netN,cfg,Xtest,Utest); per=[]
        for tv in np.linspace(0,1,11):
            Xn=Xsp.copy(); Xn[:,3]=tv; per.append([float(tv),evaluate(None,netN,cfg,tt(Xn),geom.analytic_at(Xn))["rel_l2"]])
        m["time"]=time.time()-t0
        return dict(netN=netN,cfg=cfg,hist=hist,metrics=m,per_time=per,geom=geom)


# --------------------------------------------------------------------------
# Cell 39
# --------------------------------------------------------------------------

if "C" in PART:
    cfg_cyl=base_cfg(bc_ic="soft",time_marching=True,causal=True,relative_anchor=True,activation="adaptive",
                     lbfgs=True,width=160,depth=4,adam_per_window=1200,lbfgs_iters=2500,
                     n_colloc=10000,n_anchor=10000,n_bc=5000,n_ic=5000,windows=[0.15,0.3,0.5,0.7,0.85,1.0])
    res_cyl=train_geom(make_cyl(),cfg_cyl,verbose=True); m=res_cyl["metrics"]
    print("CYLINDER  L2=%.4f  R2=%.5f  RMSE=%.2e  max=%.2e  time=%.0f s"%(m["rel_l2"],m["r2"],m["rmse"],m["max_err"],m["time"]))

    _rc,_zc,_cs=cyl_fdm(); _R2,_Z2=np.meshgrid(_rc,_zc,indexing="ij"); fdm_err={}
    for tv,uu in _cs.items():
        Pp=np.column_stack([CYL["cx"]+_R2.ravel(),np.full(_R2.size,CYL["cy"]),_Z2.ravel(),np.full(_R2.size,tv)])
        ua=cyl_analytic_at(Pp).ravel(); fdm_err[tv]=np.linalg.norm(uu.ravel()-ua)/np.linalg.norm(ua)
    per=res_cyl["per_time"]
    plt.figure(figsize=(6.6,3.6))
    plt.plot([r[0] for r in per],[r[1]*100 for r in per],"o-",label="PINN vs series")
    plt.plot(list(fdm_err.keys()),[v*100 for v in fdm_err.values()],"s--",label="finite differences vs series")
    plt.xlabel("t"); plt.ylabel("relative L2, %"); plt.title("Cylinder: PINN and FDM against the series")
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(f"{SAVE_DIR}/C_cyl_pertime.png"); plt.show()

    t_show=0.5; G=48; rr=np.linspace(0,CYL["R"],G); zz=np.linspace(0,CYL["H"],G); RRg,ZZg=np.meshgrid(rr,zz,indexing="ij")
    Pp=np.column_stack([CYL["cx"]+RRg.ravel(),np.full(RRg.size,CYL["cy"]),ZZg.ravel(),np.full(RRg.size,t_show)])
    with torch.no_grad(): up=compose(res_cyl["cfg"],None,res_cyl["netN"],tt(Pp))[0].cpu().numpy().reshape(G,G)
    ua=cyl_analytic_at(Pp).reshape(G,G); uf=_cs[t_show]
    fig,ax=plt.subplots(1,4,figsize=(14,3.4))
    for a_,dd,ttl in zip(ax,[up,ua,uf,np.abs(up-ua)],["PINN","series","FDM","|PINN - series|"]):
        im=a_.imshow(dd.T,origin="lower",extent=[0,CYL["R"],0,CYL["H"]],cmap="viridis",aspect="auto")
        a_.set_title("%s, t=%.1f"%(ttl,t_show)); a_.set_xlabel("r"); a_.set_ylabel("z"); fig.colorbar(im,ax=a_,fraction=0.046)
    plt.tight_layout(); plt.savefig(f"{SAVE_DIR}/C_cyl_slice.png"); plt.show()


# --------------------------------------------------------------------------
# Cell 40
# --------------------------------------------------------------------------

if "C" in PART:
    cfg_sph=base_cfg(bc_ic="soft",time_marching=True,causal=True,relative_anchor=True,activation="adaptive",
                     lbfgs=True,width=160,depth=4,adam_per_window=1200,lbfgs_iters=2500,
                     n_colloc=10000,n_anchor=10000,n_bc=5000,n_ic=5000,windows=[0.15,0.3,0.5,0.7,0.85,1.0])
    res_sph=train_geom(make_sph(),cfg_sph,verbose=True); m=res_sph["metrics"]
    print("SPHERE  L2=%.4f  R2=%.5f  RMSE=%.2e  max=%.2e  time=%.0f s"%(m["rel_l2"],m["r2"],m["rmse"],m["max_err"],m["time"]))

    _rs,_ss=sph_fdm(); fdm_err={}
    for tv,uu in _ss.items():
        Pp=np.column_stack([SPH["cx"]+_rs,np.full(_rs.size,SPH["cy"]),np.full(_rs.size,SPH["cz"]),np.full(_rs.size,tv)])
        ua=sph_analytic_at(Pp).ravel(); mm=_rs>1e-6; fdm_err[tv]=np.linalg.norm(uu[mm]-ua[mm])/np.linalg.norm(ua[mm])
    per=res_sph["per_time"]
    plt.figure(figsize=(6.6,3.6))
    plt.plot([r[0] for r in per],[r[1]*100 for r in per],"o-",label="PINN vs series")
    plt.plot(list(fdm_err.keys()),[v*100 for v in fdm_err.values()],"s--",label="finite differences vs series")
    plt.xlabel("t"); plt.ylabel("relative L2, %"); plt.title("Sphere: PINN and FDM against the series")
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(f"{SAVE_DIR}/C_sph_pertime.png"); plt.show()

    plt.figure(figsize=(6.6,3.8)); rr=np.linspace(1e-3,SPH["R"],120)
    for tv,col in zip([0.1,0.5,1.0],["#1f77b4","#ff7f0e","#2ca02c"]):
        Pp=np.column_stack([SPH["cx"]+rr,np.full(rr.size,SPH["cy"]),np.full(rr.size,SPH["cz"]),np.full(rr.size,tv)])
        with torch.no_grad(): up=compose(res_sph["cfg"],None,res_sph["netN"],tt(Pp))[0].cpu().numpy().ravel()
        ua=sph_analytic_at(Pp).ravel()
        plt.plot(rr,ua,"-",color=col,label="series t=%.1f"%tv); plt.plot(rr,up,"o",color=col,ms=3,label="PINN t=%.1f"%tv)
    plt.xlabel("r"); plt.ylabel("u"); plt.title("Sphere: radial profile u(r)"); plt.legend(fontsize=8,ncol=3); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{SAVE_DIR}/C_sph_profile.png"); plt.show()


# --------------------------------------------------------------------------
# Artifact download (Colab only)
# --------------------------------------------------------------------------

# [merged] the notebook offered a Colab download here
import shutil
try:
    print('results archived to',
          shutil.make_archive('results', 'zip', SAVE_DIR))
except Exception as _e:
    print('could not archive results:', _e)
