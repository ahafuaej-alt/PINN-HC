"""One-thread matched workload. Run without other jobs when comparing wall time."""
from fast import *
from scipy.fft import dstn,idstn
from scipy.interpolate import RegularGridInterpolator
from time import perf_counter,process_time
import platform,scipy,sys
torch.set_num_threads(1);torch.set_num_interop_threads(1)
rng=np.random.default_rng(4807);ts=np.arange(1,11)/10
P=np.column_stack([rng.random((15000,3)),np.repeat(ts,1500)])
m=model(glob.glob('../full_budget/original/*.pt')[0])
def fd(N):
 j=np.arange(1,N);v=4*N*N*np.sin(pi*j/(2*N))**2;L=.5*(v[:,None,None]+v[None,:,None]+v)
 q=dstn(np.ones_like(L),type=1,workers=1)/L
 a=np.arange(N+1)/N;out=[]
 for i,t in enumerate(ts):
  u=idstn(-q*np.expm1(-L*t),type=1,workers=1)
  out.append(RegularGridInterpolator((a,a,a),np.pad(u,1))(P[i*1500:i*1500+1500,:3]))
 return np.concatenate(out)
def pinn():return evaluate(m,P,0)
def reference(N):
 n=pi*np.arange(1,N+1,2);L=.5*(n[:,None,None]**2+n[None,:,None]**2+n[None,None,:]**2)
 out=[]
 for p,t in zip(np.split(P,10),ts):
  c=(-np.expm1(-t*L)/L).reshape(len(n),-1)
  for b in np.array_split(p,10):
   x,y,z=[4*np.sin(np.outer(v,n))/n for v in b[:,:3].T]
   out.append(np.einsum('ij,ij->i',x@c,(y[:,:,None]*z[:,None,:]).reshape(len(x),-1)))
 return np.concatenate(out)
print(platform.platform(),sys.version,torch.__version__,scipy.__version__,np.__version__,flush=True)
r=reference(81);print('reference',err(reference(41),r))
keys=['PINN',24,32,40,48,50,52,64];fs={k:(pinn if k=='PINN' else lambda k=k:fd(k)) for k in keys}
with open('cost_raw.csv','w') as f:
 w=csv.writer(f);w.writerow(['block','method','wall_ms','cpu_ms','rel_pct'])
 for it in range(-2,15):
  for j in rng.permutation(len(keys)):
   k=keys[j];a=process_time();b=perf_counter();u=fs[k]();wt=perf_counter()-b;cpu=process_time()-a
   w.writerow([it,k,wt*1e3,cpu*1e3,err(u,r)])
  f.flush()
rows=list(csv.DictReader(open('cost_raw.csv')))
for k in keys:
 v=np.array([[float(r[j]) for j in ['wall_ms','cpu_ms','rel_pct']] for r in rows if r['method']==str(k) and int(r['block'])>=0])
 print(k,np.percentile(v,[25,50,75],axis=0).round(5).tolist())
