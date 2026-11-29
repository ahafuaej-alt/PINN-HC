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

"""Часть C: E4 — эталоны u0=0, маскированный МКР, геометрии, единая модель."""
CELLS = []

CELLS.append(("markdown", r"""# E4. Единая модель для разных геометрий (вход — функция расстояния)
**Идея.** Геометрия подаётся сети дополнительным входом — гладкой аппроксимирующей функцией расстояния до границы $w(x)$ (approximate distance function, ADF; это не знаковое расстояние SDF, а $R$-функция, гладко зануляющаяся на границе): $w>0$ внутри, $w=0$ ровно на границе. Вход сети — $(x,y,z,t,w,\nabla w)$, температура строится жёстким анзацем
$$u(x,t) = t\cdot w(x)\cdot N(x,y,z,t,w,\nabla w),$$
так что $u=0$ на границе и при $t=0$ **точно, для любой геометрии одним и тем же способом** — слагаемых ГУ/НУ в лоссе нет вовсе. Градиент $\nabla w$ (считается автодифференцированием функции расстояния, доступен и для незнакомых областей) снимает узкое место смешанной формулировки: без него одной сети не хватает, чтобы согласовать $p=\nabla u$ сразу на трёх геометриях, и ошибка застревает на ~11–12 %. Для минимальной ошибки добавляются **якоря** — опорные значения точного ряда во внутренних точках (data-assisted, флаг `USE_ANCHOR_UNIFIED`); чистый anchor-free режим (только физика) даёт ~11 % и служит сравнением.

**Постановка:** $u_t = a\Delta u + q$, $a=0{,}5$, $q=1$, $u_0=0$ (прогрев источником из холодного состояния) — НУ одинаково для всех областей, поэтому одна модель корректна на любой геометрии.

**План:** обучение сразу на трёх областях (куб, цилиндр, шар) → проверка на их held-out → **zero-shot** (без дообучения!) на двух незнакомых областях: эллипсоид (0,5; 0,4; 0,3) и цилиндр другого размера (R=0,35, H=0,8) → сравнение со «специалистами» (та же сеть, обученная на одной геометрии).

**Эталоны:** точные ряды при $u_0=0$ (куб — тройной синус-ряд; цилиндр — Фурье–Бесселя, любые R,H; шар — через $w=ru$), плюс **универсальный маскированный 3D МКР** (явная схема на декартовой сетке, узлы вне области обнулены) — он же единственный эталон для эллипсоида. Ошибка staircase-границы МКР — порядка $O(h)$, поэтому для эллипсоида берётся **Ричардсон-экстраполяция по двум сеткам** $4u_{64}-3u_{48}$: на шаре это снижает ошибку эталона с ~3,7 % (одна сетка N=64) до ~0,8 % (ячейка калибровки ниже), что делает zero-shot на эллипсоиде количественно осмысленным."""))

CELLS.append(("markdown", r"""## E4a. Эталоны при u₀=0 и маскированный МКР (+ калибровка)"""))

CELLS.append(("code", r"""from scipy.special import j0 as _j0, j1 as _j1, jn_zeros
_M_CYL,_N_CYL=24,16; _ALPHA=jn_zeros(0,_M_CYL); _J1A=_j1(_ALPHA); _NM_SPH=150

def cube0_at(P,N=41):
    '''Куб [0,1]^3, u0=0: только вынужденная часть ряда.'''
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
    return fdm_ref_richardson(fname,w_np)"""))

CELLS.append(("code", r"""# --- Калибровка маскированного МКР на шаре (единственная область без аналитики — эллипсоид —
#     наследует тот же порядок точности; шар откалиброван против точного ряда). Имя кэша "sph"
#     совпадает с G_SPH.fname, поэтому эти сетки переиспользуются при оценке шара. ---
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
        for tv in (0.3,0.5,1.0):   # времена из сетки save_t (0.1..1.0); 0.25 в неё не входит
            P4=np.column_stack([Pc,np.full(len(Pc),tv)])
            if tag=="N48":   uf=trilinear(g48,s48[tv],P4)
            elif tag=="N64": uf=trilinear(g64,s64[tv],P4)
            else:            uf=4.0*trilinear(g64,s64[tv],P4)-3.0*trilinear(g48,s48[tv],P4)
            ua=sph0_at(P4).ravel()
            errs.append(float(np.linalg.norm((uf-ua)[inr])/np.linalg.norm(ua[inr])))
        CAL[tag]=errs
        print("Калибровка МКР(маска, интерьер), шар, %-10s: relL2(МКР vs ряд) = %s"%(
              tag,", ".join("%.4f"%e for e in errs)))
    FDM_REF_ERR=float(np.mean(CAL["richardson"]))   # эталон для эллипсоида — Ричардсон
    print("=> точность эталона для эллипсоида (Ричардсон 4·64−3·48): ~%.2f %% "
          "(против ~%.2f %% у одиночной N=64) — учитывать при чтении zero-shot ошибок эллипсоида"%(
          100*FDM_REF_ERR,100*float(np.mean(CAL["N64"]))))
    json.dump({"cal":CAL,"ref_err_richardson":FDM_REF_ERR},
              open(f"{SAVE_DIR}/e4_fdm_calibration.json","w"),indent=2)"""))

CELLS.append(("markdown", r"""## E4b. Геометрии: гладкие функции расстояния w, выборки, эталоны
$w$ — произведение гладких «внутренних» функций, нормированное на 1 в центре: куб $64\,x(1{-}x)y(1{-}y)z(1{-}z)$; цилиндр $(1-r^2/R^2)\cdot 4z'(H{-}z')/H^2$; шар и эллипсоид $1-\sum((x_i-c_i)/a_i)^2$. Все обращаются в нуль ровно на границе и гладки внутри (пригодны и как анзац, и как вход сети)."""))

CELLS.append(("code", r"""CTR=0.5
# w-функции и их АНАЛИТИЧЕСКИЙ градиент ∇w (в замкнутой форме — быстрее и точнее автодифа;
# крепим как атрибут wt.grad, compose_u берёт его). Каждый .grad(X)->(N,3).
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

# --- граничные выборки (только для рисунков-облаков) ---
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

# --- параметрический шар с аналитическим ∇w ---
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
# БОГАТОЕ параметрическое семейство (покрывает диапазон дескрипторов -> zero-shot = интерполяция)
TRAIN_GEOMS=[G_CUBE, geom_cyl(0.5,1.0), geom_cyl(0.4,1.0), geom_cyl(0.3,1.0),
             geom_sph(0.5), geom_sph(0.42), geom_sph(0.35)]
# zero-shot: незнакомые ПРОМЕЖУТОЧНЫЕ размеры того же семейства (интерполяция), с аналитикой
ZS_GEOMS=[geom_cyl(0.45,1.0), geom_sph(0.38)]
# out-of-family (иной тип формы: анизотропный эллипсоид, цилиндр другой высоты) — экстраполяция
G_ELL =GeomU("эллипсоид (out-of-family)","ell",wt_ell,wnp_ell,None,make_bdry_ell((0.5,0.4,0.3)),has_analytic=False)
G_CYLP=GeomU("цил R=0.35 H=0.8 (out-of-family)","cylP",wt_cylP,wnp_cylP,lambda P: cyl0_at(P,0.35,0.8,z0=0.1),make_bdry_cyl(0.35,0.8,0.1))
OOF_GEOMS=[G_ELL,G_CYLP]

# --- УСЛОВЛИВАНИЕ: глобальные дескрипторы геометрии (объём V, средний ADF <w>, размер V^(1/3)) ---
NG=3
def gfeat_for(wnp):
    rng=np.random.default_rng(0); P=rng.random((300000,4)); ins=wnp(P)>0; V=float(ins.mean()); wv=wnp(P)[ins]
    return np.array([V,float(wv.mean()),V**(1./3.)])
_ALLG=TRAIN_GEOMS+ZS_GEOMS+OOF_GEOMS
for gg in _ALLG: gg.gf=gfeat_for(gg.wnp)
_GFM=np.mean([gg.gf for gg in TRAIN_GEOMS],0); _GFS=np.std([gg.gf for gg in TRAIN_GEOMS],0)+1e-9
for gg in _ALLG: gg.wt.gfeat=tt(((gg.gf-_GFM)/_GFS).reshape(1,-1))
print("Обучение (%d форм):"%len(TRAIN_GEOMS),[g.fname for g in TRAIN_GEOMS])
print("Zero-shot (интерполяция):",[g.fname for g in ZS_GEOMS],"| out-of-family:",[g.fname for g in OOF_GEOMS])"""))

CELLS.append(("markdown", r"""## E4c. Композит единой модели и обучение
$u = t\cdot w(x)\cdot N(x,y,z,t,w)$; невязка MIM конечными разностями — при сдвиге точки на $\pm h$ значение $w$ пересчитывается, так что производные анзаца учитываются автоматически, без аналитических производных $w$. Лосс = сумма четырёх невязок по всем обучаемым геометриям (равные веса геометрий); слагаемых ГУ/НУ и якорей нет."""))

CELLS.append(("code", r"""def _wgrad_auto(wt,X):
    # фолбэк: ∇w автодифом (если у wt нет аналитического .grad). enable_grad — чтобы работал под no_grad.
    with torch.enable_grad():
        Xp=X[:,:3].detach().requires_grad_(True); w=wt(Xp)
        gw,=torch.autograd.grad(w.sum(),Xp,create_graph=False)
    return gw.detach()
def compose_u(netN,X,wt):
    w=wt(X)
    gw=wt.grad(X) if hasattr(wt,"grad") else _wgrad_auto(wt,X)   # ∇w в замкнутой форме (быстро)
    gf=wt.gfeat.expand(X.shape[0],-1)   # глобальные дескрипторы геометрии (условливание амплитуды)
    raw=netN(torch.cat([X,w,gw,gf],1))  # вход (x,y,z,t, w, ∇w, gfeat) -> in_dim = 8 + NG
    u=X[:,3:4]*w*raw[:,0:1]             # ∇w снимает узкое место p=grad u; gfeat калибрует амплитуду под форму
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
    # held-out для трекинга (только обучаемые геометрии, у них есть аналитика)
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
        # по одной геометрии: backward сразу освобождает граф -> пик памяти ~1 геометрия, не 3
        # (позволяет полный размер сети 256x5 на 3ГБ GPU). Возвращает суммарный лосс (для L-BFGS).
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
    return netN,hist"""))
