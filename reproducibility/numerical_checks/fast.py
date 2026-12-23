import numpy as np,torch,glob,json,csv,hashlib,collections
from scipy.special import jn_zeros,j0,j1
from pathlib import Path
torch.set_default_dtype(torch.float64);torch.set_num_threads(3)
pi=np.pi
G=[(0,1),(0.5,1),(.4,1),(.3,1),(.5,0),(.42,0),(.35,0),(.3,0),(.25,0),(.22,0),(.25,1),(.2,1),(.5,.7)]
def geo(P,i):
 r,h=G[i];x=P[:,:3];d=x-.5
 if not r:
  f=4*x*(1-x);w=f.prod(1);grad=4*(1-2*x)*f.roll(1,1)*f.roll(2,1);lam=3*pi**2;ok=((x>0)&(x<1)).all(1)
 elif h:
  z=x[:,2];a=1-(d[:,:2]**2).sum(1)/r**2;b=4*z*(h-z)/h**2
  w=a*b;grad=torch.column_stack((-2*d[:,:2]*b[:,None]/r**2,4*(h-2*z)*a/h**2));lam=(jn_zeros(0,1)[0]/r)**2+(pi/h)**2;ok=(a>0)&(z>0)&(z<h)
 else:
  w=1-(d*d).sum(1)/r**2;grad=-2*d/r**2;lam=(pi/r)**2;ok=w>0
 return w,grad,lam,ok
p=torch.tensor(np.random.default_rng(0).random((300000,4)))
desc=[]
for i in range(13):
 w,_,_,ok=geo(p,i);v=ok.double().mean().item();desc.append([v,w[ok].mean().item(),v**(1/3)])
D=torch.tensor(desc);D=(D-D[:7].mean(0))/(D[:7].std(0,unbiased=False)+1e-9)
def model(path):
 m=torch.load(path,map_location='cpu',weights_only=True)
 assert not m['w'][:,4:].count_nonzero()
 return m
def predict(m,x,i):
 w,g,l,_=geo(x,i);z=torch.column_stack((x,w,g/l**.5,D[i].expand(len(x),3)))
 for j in range(7):
  z=z@m[f'lin.{j}.weight'].T+m[f'lin.{j}.bias']
  if j==0:z=z.sin()
  elif j<6:
   a,b,c,d=m['w'][j-1,:4].softmax(0)
   z=a*z.sin()+b*z.cos()+c*z.tanh()+d*torch.nn.functional.gelu(z)
 u=-torch.expm1(-.5*l*x[:,3])*2/l*w*z[:,0]
 return torch.column_stack((u,z[:,1:]))
def ref(P,i,k=1):
 r,h=G[i];x,y,z,t=P.T
 if not r:
  n=np.arange(1,42*k,2)*pi
  s=[4*np.sin(np.outer(v,n))/n for v in (x,y,z)]
  l=(n[:,None,None]**2+n[None,:,None]**2+n[None,None,:]**2)*.5
  def calc(b):return np.einsum('ij,ik,il,jkl->i',*b,1/l,optimize=True)
  e=np.exp(-np.outer(t,n*n/2))
  return calc(s)-calc([v*e for v in s])
 if h:
  b=jn_zeros(0,24*k);n=pi*np.arange(1,32*k,2)
  u=2*j0(np.outer(np.hypot(x-.5,y-.5),b/r))/(b*j1(b));v=4*np.sin(np.outer(z,n/h))/n
  l=(b[:,None]**2/r**2+n[None,:]**2/h**2)*.5
  def calc(u,v):return ((u@(1/l))*v).sum(1)
  return calc(u,v)-calc(u*np.exp(-np.outer(t,(b/r)**2/2)),v*np.exp(-np.outer(t,(n/h)**2/2)))
 n=np.arange(1,150*k+1);l=.5*(n*pi/r)**2
 return (np.sinc(np.outer(np.linalg.norm(P[:,:3]-.5,axis=1),n/r))*(2*(-1.)**(n+1)/l)*(-np.expm1(-np.outer(t,l)))).sum(1)
def err(u,y):return np.linalg.norm(u-y)/np.linalg.norm(y)*100
def evaluate(m,P,i):return torch.cat([predict(m,x,i)[:,0] for x in torch.tensor(P).split(2000)]).detach().numpy()
def sha(a):return hashlib.sha256(a.tobytes()).hexdigest()
if __name__=='__main__':
 pts=np.load('../full_budget/A_evaluation_points.npz');paths=sorted(glob.glob('../full_budget/*/*.pt'));ms=[model(f) for f in paths];print(paths)
 rows=list(csv.DictReader(open('../full_budget/A_errors.csv',encoding='utf-8-sig')))
 val=[];delta=[];out=[]
 for i in range(13):
  for q in (['val','test'] if i<7 else ['test']):
   p=pts[q+'_x'+str(i)];y=pts[q+'_u'+str(i)]
   assert geo(torch.tensor(p),i)[3].all() and (p[:,3]>0).all() and (p[:,3]<1).all()
   ys=ref(p,i);assert max(abs(ys-y))<1e-12
   u=[evaluate(m,p,i) for m in ms];a=[err(v,y) for v in u]
   if q=='val':val.append(a);continue
   assert not i<7 or not set(map(tuple,p)).intersection(map(tuple,pts['val_x'+str(i)]))
   refined=ref(p,i,2)
   row=rows[i];d=max(abs(v-float(row[key])) for key,v in zip(['original_checkpoint_percent','seed_137_percent','seed_2026_percent','seed_42_percent'],a))
   delta.append(d);out.append([row['domain'],len(p),err(y,refined),*a,*[err(v,refined) for v in u]])
   print(i,np.round(out[-1][2:],6),flush=True)
 with open('refinement.csv','w') as f:
  t=csv.writer(f);t.writerow(['domain','N','reference_change_pct']+[k+s for k in ['original_ref_','refined_ref_'] for s in ['base','137','2026','42']]);t.writerows(out)
 print('max A',max(delta))
 for j,path in enumerate(paths[1:],1):
  folder=Path(path).parent;hist=[json.loads(l) for l in open(folder/'history.jsonl')];best=1e9
  for r in hist[8:]:
   keep=r['validation']<best-1e-4;assert keep==r['selected']
   if keep:best=r['validation'];index=r['chunk']
  print(folder,index,best,np.mean(val,0)[j]/100,min(r['validation'] for r in hist))
  assert abs(best-np.mean(val,0)[j]/100)<1e-10
 p=np.random.default_rng(777).random((15000,4));y=ref(p,0)
 for f in sorted(Path('../gpu_benchmark/gpu_results').glob('*/model.pt')):
  m=model(f);meta=json.load(open(f.parent/'sample_hashes.json'));r=next(r for r in json.load(open(f.parent/'summary.json')) if r['phase']=='accuracy')
  rng=np.random.default_rng(r['seed'])
  for h in meta['collocation_sha256']:
   x=rng.random((2500,4));x[:1250,3]**=2;assert sha(x)==h
  assert sha(p)==meta['test_points_sha256']
  d=err(evaluate(m,p,0),y)-r['rel_l2_pct'];print(f,d);assert abs(d)<1e-9
