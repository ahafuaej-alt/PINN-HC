"""Generate the browser's precomputed field arrays and numerical diagnostics.
No training. All displayed model arrays use the deposited final checkpoint.
"""
import argparse, copy, json, hashlib
from pathlib import Path
import numpy as np, torch
from scipy.special import jn_zeros, j1
from .family import TRAIN, TRANSFER, Net, compose, tt, cloud_with_time, A, Q
from .references import sphere_transient
ROOT=Path(__file__).resolve().parents[1]

def label(g):
    return g.name.replace('куб','Cube').replace('цилиндр','Cylinder').replace('шар','Sphere')+(' H=1' if g.name.startswith('цилиндр') and 'H=' not in g.name else '')

def box_modal(lx,ly,lz,n):
    k=np.arange(1,2*n,2,dtype=float); sign=(-1.)**np.arange(n); p=sign/k
    xy=k[:,None]**2/lx**2+k[None,:]**2/ly**2; pxy=p[:,None]*p[None,:]
    signed=abs_sum=0.
    for z,pz in zip(k,p):
        a=(64/np.pi**5)*pxy*pz/(xy+z*z/lz**2)
        signed+=a.sum(); abs_sum+=np.abs(a).sum()
    lam=np.pi**2*(1/lx**2+1/ly**2+1/lz**2); first=64/np.pi**3/lam
    return lam*signed,abs(first)/abs_sum

def cyl_modal(r,h,n):
    al=jn_zeros(0,n); k=np.arange(1,2*n,2); l=(al[:,None]/r)**2+(np.pi*k[None,:]/h)**2
    a=(8/(np.pi*al[:,None]*j1(al)[:,None]*k[None,:]))*((-1.)**np.arange(n))[None,:]/l
    return l[0,0]*a.sum(),abs(a[0,0])/np.abs(a).sum()

def sph_modal(r,n):
    k=np.arange(1,n+1); lam=(k*np.pi/r)**2; a=2*(-1.)**(k+1)/lam
    return lam[0]*a.sum(),abs(a[0])/np.abs(a).sum()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--checkpoint',type=Path,default=ROOT/'weights/e4_unified_spectral_gwn.pt');args=p.parse_args()
    torch.set_num_threads(4); net=Net(11); net.load_state_dict(torch.load(args.checkpoint,weights_only=True,map_location='cpu'));net.eval()
    frames=[]; times=[0,.02,.05,.1,.25,.5,1.]; ngrid=41; coords=np.linspace(0,1,ngrid); xx,yy=np.meshgrid(coords,coords,indexing='xy')
    for g in TRAIN+TRANSFER:
        z=.35 if 'H=0.7' in g.name else .5; pp=np.column_stack([xx.ravel(),yy.ravel(),np.full(xx.size,z),np.zeros(xx.size)]);mask=g.inside(pp)
        # Boundary points omitted (strict interior); nulls prevent plotting outside.
        rs=[]
        for t in times:
            P=pp[mask].copy(); P[:,3]=t
            with torch.no_grad(): u=compose(net,tt(P),g)[0].numpy().ravel()
            ref=g.exact(P).ravel(); err=np.abs(u-ref)
            arrays=[]
            for field in [u,ref,err]:
                values=[None]*len(pp)
                for i,v in zip(np.flatnonzero(mask),field): values[int(i)]=float(f'{v:.9g}')
                arrays.append(values)
            norm=float(np.linalg.norm(ref)); rs.append({'time':t,'pinn':arrays[0],'reference':arrays[1],'error':arrays[2],'rel_l2_percent':float(100*np.linalg.norm(u-ref)/norm) if norm else None,'max_abs_error':float(err.max())})
        frames.append({'domain':label(g),'z':z,'n':ngrid,'frames':rs})
    ts=np.linspace(0,1,1001); heating=[]
    for g in [TRAIN[0],TRAIN[1],TRAIN[4]]:
        P=np.column_stack([np.full((len(ts),3),.5),ts]);ref=g.exact(P).ravel()
        with torch.no_grad():u=compose(net,tt(P),g)[0].numpy().ravel()
        heating.append({'domain':label(g),'t':ts.tolist(),'pinn':u.tolist(),'reference':ref.tolist()})
    # Separate diagnostic: specialist analytical initial-mode solution, not a recovered specialist PINN.
    center={'t':ts.tolist(),'initial_eigenmode_reference':sphere_transient(0,ts).tolist(),'zero_initial_reference':sphere_transient(0,ts,initial_eigenmode=False).tolist()}
    modal=[]
    for n in [32,128,512]:
        for name,f in [('Cube',lambda:box_modal(1,1,1,n)),('Box 1×1×0.2',lambda:box_modal(1,1,.2,n)),('Box 1×1×0.1',lambda:box_modal(1,1,.1,n)),('Cylinder R=0.50 H=1',lambda:cyl_modal(.5,1,n)),('Cylinder R=0.40 H=1',lambda:cyl_modal(.4,1,n)),('Cylinder R=0.30 H=1',lambda:cyl_modal(.3,1,n)),('Cylinder R=0.25 H=1',lambda:cyl_modal(.25,1,n)),('Sphere (all radii)',lambda:sph_modal(.5,n))]:
            c,m=f();modal.append({'domain':name,'modes_per_index':n,'C':float(c),'MS1':float(m)})
    # Eigenvalue sensitivity on precisely the held-out cloud used for Table 7.
    sensitivity=[]
    for g in TRAIN:
        P=cloud_with_time(g,15000,777,77); ref=g.exact(P).ravel();norm=np.linalg.norm(ref)
        for delta in [-.04,-.02,-.01,0,.01,.02,.04]:
            trial=copy.copy(g);trial.lam1=g.lam1*(1+delta)
            with torch.no_grad():u=compose(net,tt(P),trial)[0].numpy().ravel()
            sensitivity.append({'domain':label(g),'lambda_perturbation_percent':delta*100,'relative_l2_percent':float(100*np.linalg.norm(u-ref)/norm)})
    out={'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),'fields':frames,'heating':heating,'sphere_center':center,'modal':modal,'eigenvalue_sensitivity':sensitivity,'field_protocol':'New fixed-checkpoint evaluation: 41×41 uniform grid, strict physical interior mask, seven discrete times, no interpolation in time, no retraining. Slice metrics are not space–time test metrics.','modal_protocol':'Analytical center-mode signed sum for C; first absolute term divided by sum of absolute contributions for MS1; n counts contributing indices (odd sine indices for boxes and axial cylinder).','heating_protocol':'Fixed center, 1001 time samples; working analytical series. Reference threshold values for manuscript Figure 25 are separate.'}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as f:json.dump(out,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    print('Wrote',args.out,'bytes',args.out.stat().st_size,flush=True)
if __name__=='__main__':main()
