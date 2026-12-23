from bounded import *
import zipfile
torch.set_num_threads(1)
def read(name):return json.loads(Path('../representation/four_arm/primary',name+'.json').read_text(encoding='utf-8-sig'))
es=read('evaluation_samples')
pts=np.load('../full_budget/A_evaluation_points.npz')
def cloud(i,rng,n):
 x=[]
 while sum(map(len,x))<n:
  p=rng.random((int(n*2.5),3));ok=geo(torch.tensor(p),i)[3].numpy();x.append(p[ok])
 return np.concatenate(x)[:n]
for group,seed in zip(['validation','test','transfer'],[321009,777077,777078]):
 rng=np.random.default_rng(seed)
 for j,row in enumerate(es[group]):
  i=j+7*(group=='transfer');n=row['n']
  v=np.column_stack([cloud(i,rng,n),rng.random(n)])
  assert sha(v)==row['points_sha256']
print('R2 regenerated all sampled point hashes')
for q,n,r,s in [('val',4000,321,9),('test',15000,777,77)]:
 for i in range(7 if q=='val' else 13):
  N=8000 if i>=7 else n
  v=np.column_stack([cloud(i,np.random.default_rng(r),N),np.random.default_rng(s).random(N)])
  assert np.array_equal(v,pts[q+'_x'+str(i)])
print('A all samples matched')
for seed in (42,137,2026):
 rng=np.random.RandomState(seed)
 outside=[]
 for rep in range(9):
  for i in range(7):
   p=cloud(i,rng,2500);t=rng.random(2500);t[:1250]**=2;X=torch.tensor(np.column_stack([p,t]))
   spatial=~torch.stack([geo(X+sgn*shift,i)[3] for shift in torch.eye(4)[:3]*1e-4 for sgn in [-1,1]]).all(0).numpy()
   outside.append([(t<1e-4).sum(),spatial.sum(),(spatial|(t<1e-4)|(t>1-1e-4)).sum()])
 print('A outside',seed,np.sum(outside,0))
for seed in [42,137,2026]:
 rng=np.random.default_rng(seed)
 for j in range(2):
  p=rng.random((2500,4));p[:1250,3]**=2;print('B outside',seed,j,((p<1e-4)|(p>1-1e-4)).any(1).sum())
for tag,m in [('initial',init(42,'B')),('trained',model('../gpu_benchmark/gpu_results/B_42/model.pt')),('unified',model(glob.glob('../full_budget/original/*.pt')[0]))]:
 p=torch.tensor(np.random.default_rng(404).random((64,4)))
 for j in range(2):
  if j:
   for l in range(4):p[l::4,l]=1e-5
  def grad(k):
   for t in m.values():t.requires_grad_(True)
   r=residual(m,p,k);loss=r.square().mean(0).sum()
   g=torch.cat([v.flatten() for v in torch.autograd.grad(loss,list(m.values()))])
   for t in m.values():t.requires_grad_(False)
   return r.detach().numpy(),g.numpy()
  b,g=grad('B');c,h=grad('C')
  print(tag,j,'max residual',abs(b-c).max(),'gradient relative',err(h,g)/100)
p=pts['test_x0'].copy();m=model(glob.glob('../full_budget/original/*.pt')[0])
for t in [.001,.01,.1,1]:
 p[:,3]=t
 # Constant time permits a single, high-order tensor contraction.
 def exact(N):
  n=pi*np.arange(1,N+1,2)
  l=.5*(n[:,None,None]**2+n[None,:,None]**2+n[None,None,:]**2)
  a=-np.expm1(-l*t)/l
  x,y,z=[4*np.sin(np.outer(v,n))/n for v in p[:,:3].T]
  return np.concatenate([((x[j:j+250]@a.reshape(len(n),-1)).reshape(-1,len(n),len(n))@z[j:j+250,:,None])[:,:,0].__mul__(y[j:j+250]).sum(1) for j in range(0,len(p),250)])
 y=exact(41);v=exact(81);u=evaluate(m,p,0)
 print('early cube',t,err(u,y),err(u,v),err(y,v),max(abs(u-v)))
