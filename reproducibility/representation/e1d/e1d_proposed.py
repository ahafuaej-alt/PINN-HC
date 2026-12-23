"""Proposed E1-D replacement helpers for R2; NOT trained. CPU manufactured-field self-test only."""
import math,json,sys
import torch

def fields_full_scaled(net,Y,g,scale,origin,a=.5,q=1.):
    # Y=(xi,tau), reconstruct physical X for shared geometry features.
    X=Y/scale+origin
    raw=net(torch.cat([Y,g.w(X),g.w_grad(X)/math.sqrt(g.lam1),g.gfeat.expand(len(X),-1)],1))
    theta=Y[:,3:4]*g.w(X)*raw[:,:1]
    P=raw[:,1:]
    return theta,P

def physical_fields(theta,P,lam,a=.5,q=1.):
    U=q/(a*lam)
    return U*theta,U*math.sqrt(lam)*P

def residual_full_scaled(net,X,g,scale,origin,h=1e-4,physical_step=True):
    # Same physical collocation points as A/B/C. Preserve physical FD offsets by default.
    Y=(X-origin)*scale; delta=scale*h if physical_step else torch.ones_like(scale)*h
    I=torch.eye(4,device=X.device,dtype=X.dtype)*delta
    th,P=fields_full_scaled(net,torch.cat([Y]+[Y+s*I[i] for i in range(4) for s in (1,-1)]),g,scale,origin)
    th=th.reshape(9,len(X),1);P=P.reshape(9,len(X),3)
    d=torch.cat([(th[2*i+1]-th[2*i+2])/(2*delta[i]) for i in range(4)],1)
    div=sum((P[2*i+1,:,i]-P[2*i+2,:,i])/(2*delta[i]) for i in range(3))
    return torch.cat([P[0]-d[:,:3],d[:,3:4]-div[:,None]-1],1)

def physical_residual_from_scaled(r,lam,a=.5,q=1.):
    return torch.cat([r[:,:3]*(q/(a*lam)*math.sqrt(lam)),r[:,3:4]*q],1)

def self_test():
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);g=torch.Generator().manual_seed(20261204);X=torch.rand((128,4),generator=g,requires_grad=True);rows=[]
    # smooth manufactured theta and independent auxiliary P, deliberately not a PDE solution.
    def f(Y):
        x,y,z,t=Y.unbind(1);theta=t*(x*x+y*z)+torch.sin(x+t);P=torch.stack([x*y+t,y*y+z,z*z+x],1);return theta,P
    def res(X,scale,lam,physical):
        Y=X*scale if physical else X;th,P=f(Y)
        if physical:th,P0=physical_fields(th[:,None],P,lam);th=th[:,0];P=P0
        d=torch.autograd.grad(th.sum(),X,retain_graph=True)[0];div=sum(torch.autograd.grad(P[:,i].sum(),X,retain_graph=True)[0][:,i] for i in range(3));return torch.cat([P-d[:,:3],(d[:,3]-(.5 if physical else 1.)*div-1)[:,None]],1)
    for lam in [3*math.pi**2,math.pi**2/.5**2,math.pi**2/.22**2]:
        scale=torch.tensor([math.sqrt(lam)]*3+[.5*lam]);Y=(X.detach()*scale).requires_grad_(True);rp=res(X,scale,lam,True);rn=res(Y,scale,lam,False);delta=(rp-physical_residual_from_scaled(rn,lam)).abs().max().item();
        # independent central differences of same manufactured fields, same physical shifts.
        h=1e-4;ds=scale*h;u,p=f(Y);d=[];dv=[]
        for i in range(4):
            shift=torch.eye(4)[i]*ds[i];up,pp=f(Y+shift);um,pm=f(Y-shift);d.append((up-um)/(2*ds[i]));
            if i<3:dv.append((pp[:,i]-pm[:,i])/(2*ds[i]))
        rf=torch.cat([p-torch.stack(d[:3],1),(d[3]-sum(dv)-1)[:,None]],1)
        # independent FD physical residual with mapped fields
        df=[];dp=[]
        for i in range(4):
            shift=torch.eye(4)[i]*h;up,pp=f((X+shift)*scale);um,pm=f((X-shift)*scale);up,pp=physical_fields(up[:,None],pp,lam);um,pm=physical_fields(um[:,None],pm,lam);df.append(((up-um)/(2*h))[:,0]);
            if i<3:dp.append((pp[:,i]-pm[:,i])/(2*h))
        _,p_phys=physical_fields(u[:,None],p,lam);rphys_fd=torch.cat([p_phys-torch.stack(df[:3],1),(df[3]-.5*sum(dp)-1)[:,None]],1);err=(rphys_fd-physical_residual_from_scaled(rf,lam)).abs().max().item();rows.append(dict(lambda1=lam,AD_chain_max_abs=delta,FD_chain_max_abs=err,FD_vs_AD_normalized_max_abs=(rf-rn).abs().max().item()))
    assert max(r['AD_chain_max_abs'] for r in rows)<1e-10 and max(r['FD_chain_max_abs'] for r in rows)<1e-8
    return dict(status='PASS',training=False,scope='manufactured fields, chain rule only; not trained E1-D or validation of PINN accuracy',rows=rows)
if __name__=='__main__':
    result=self_test();open(sys.argv[1],'w').write(json.dumps(result,indent=2));print(result)

