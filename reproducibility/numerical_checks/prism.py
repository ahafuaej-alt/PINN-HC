"""Frozen transfer to an unseen right triangular prism, no adaptation."""
from fast import *
from scipy.fft import dstn,idstn
from scipy.interpolate import RegularGridInterpolator
torch.set_num_threads(1)
def draw(seed,n):
 rng=np.random.default_rng(seed);x=rng.random((n,4));x[:,:2]=np.sort(x[:,:2],axis=1)[:,::-1];return x
def envelope(P):
 x,y,z,t=P.T
 return 108*y*(x-y)*(1-x)*z*(1-z)
q=np.random.default_rng(0).random((300000,4));ok=q[:,0]>q[:,1];v=ok.mean()
features=torch.tensor([v,envelope(q[ok]).mean(),v**(1/3)])
g=(features-D.new_tensor(desc[:7]).mean(0))/(D.new_tensor(desc[:7]).std(0,unbiased=False)+1e-9)
lam=6*pi**2
def prism(m,p):
 X=torch.tensor(p);x,y,z,t=X.T
 w=envelope(X);s=108*z*(1-z)
 grad=torch.column_stack((s*y*(1-2*x+y),s*(x-2*y)*(1-x),108*y*(x-y)*(1-x)*(1-2*z)))
 Z=torch.column_stack((X,w,grad/lam**.5,g.expand(len(x),3)))
 for j in range(7):
  Z=Z@m[f'lin.{j}.weight'].T+m[f'lin.{j}.bias']
  if j==0:Z=Z.sin()
  elif j<6:
   a,b,c,d=m['w'][j-1,:4].softmax(0)
   Z=a*Z.sin()+b*Z.cos()+c*Z.tanh()+d*torch.nn.functional.gelu(Z)
 return (-torch.expm1(-.5*lam*t)*2/lam*w*Z[:,0]).numpy()
def series(p,N):
 # source in the square is +1 below the diagonal and -1 above
 m=np.arange(1,N+1)[:,None];n=m.T;l=np.arange(1,N+1,2)
 def I(j):return (2/pi)*(j%2)/np.where(j==0,1,j)
 T=(I(m)-.5*(I(m+n)+I(m-n)))/(n*pi)
 B=4*(T-T.T)
 L=.5*pi*pi*(m[:,:,None]**2+n[:,:,None]**2+l**2)
 C=B[:,:,None]*(4/(pi*l))/L
 x,y,z,t=p.T
 axes=[pi*m[:,0],pi*n[0],pi*l]
 def contract(a,b,c):
  return np.einsum('ij,ij->i',a@C.reshape(N,-1), (b[:,:,None]*c[:,None,:]).reshape(len(a),-1))
 values=[]
 for P in np.array_split(p,max(1,len(p)//125)):
  a=[np.sin(np.outer(v,f)) for v,f in zip(P.T,axes)]
  values.append(contract(*a)-contract(*[u*np.exp(-.5*np.outer(P[:,3],f*f)) for u,f in zip(a,axes)]))
 return np.concatenate(values)
def fd(P,N,t):
 # centered finite differences on the reflected cube with continuous time integration
 a=np.arange(1,N);v=4*N*N*np.sin(pi*a/(2*N))**2
 L=.5*(v[:,None,None]+v[None,:,None]+v)
 F=np.sign(a[:,None]-a[None,:])[:,:,None]*np.ones(N-1)
 u=idstn(dstn(F,type=1)*(-np.expm1(-L*t))/L,type=1)
 return RegularGridInterpolator([np.arange(N+1)/N]*3,np.pad(u,1))(P[:,:3])
if __name__=='__main__':
 P=draw(4773757,8000);print('features',features,g,flush=True)
 a=series(P,24);b=series(P,48);c=series(P,72)
 print('ref changes',err(a,c),err(b,c),c.min(),c.max(),flush=True)
 for t in [.001,.01,.1,1]:
  p=P[:512].copy();p[:,3]=t;r=series(p,72)
  print('FD vs series',t,[err(fd(p,n,t),r) for n in [24,48,96]],flush=True)
 models=sorted(glob.glob('../full_budget/*/*.pt'))
 pred=[]
 for f in models:
  u=prism(model(f),P);pred.append(u)
  print(f,err(u,c),err(u,b),max(abs(u-c)),(u<0).sum(),flush=True)
 np.savez_compressed('prism_check.npz',p=P,ref24=a,ref48=b,ref72=c,predictions=pred,files=models)
