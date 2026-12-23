from fast import *
import zipfile,io,statistics
torch.set_num_threads(1)
runs=json.loads(Path('../representation/four_arm/primary/runs.json').read_text(encoding='utf-8-sig'))
runs.extend(json.loads(Path('../representation/e1d/primary/runs.json').read_text(encoding='utf-8-sig')))
for seed in [42,137,2026]:
 v=[r for r in runs if r['seed']==seed]
 assert len({str(x['batch_sha256']) for x in v})==len({x['initial_sha256'] for x in v})==1
 rng=np.random.default_rng(seed)
 for row in v[0]['batch_sha256']:
  for i,key in enumerate(row):
   pts=[]
   while sum(len(p) for p in pts)<384:
    X=rng.random((960,3));pts.append(X[geo(torch.tensor(X),i)[-1].numpy()])
   t=rng.random(384);t[:192]**=2
   assert sha(np.column_stack([np.concatenate(pts)[:384],t]))==key
for r in runs:
 best=1e6
 for q in r['lbfgs']:
  if q['validation_l2']<best-1e-4:best=q['validation_l2'];c=q['chunk']
 assert c==r['selected_chunk'] and abs(r['validation_l2']-best)<1e-14
 for k in ['test','transfer']:
  assert abs(np.mean(list(r[k]['domains'].values()))-r[k]['mean'])<1e-14
with open('ablation.csv','w') as f:
 wri=csv.writer(f);wri.writerow(['variant','split','seed42','seed137','seed2026','mean_pct','sd_pp'])
 for j in ['plain','amplitude','spectral','coordinates','fully_scaled']:
  for k in ['test','transfer']:
   values=[100*r[k]['mean'] for r in runs if r['variant']==j];print(j,k,np.mean(values),np.std(values,ddof=1));wri.writerow([j,k,*values,np.mean(values),np.std(values,ddof=1)])
xy=np.loadtxt('../within_family/fem_reference_2d.txt',comments='%')
assert xy.shape==(983,23)
for n in [41,81,161]:
 s=pi*np.arange(1,n+1,2);l=(s**2+s[:,None]**2)/2
 x,y=[np.sin(np.outer(v,s))*(4/s) for v in xy[:,:2].T]
 src=np.sin(xy[:,0]*pi)*np.sin(xy[:,1]*pi)
 temp=np.column_stack([src*np.exp(-pi*pi*t)+((x@(-np.expm1(-l*t)/l))*y).sum(1) for t in np.arange(21)/20])
 print('FEM',n,err(temp,xy[:,2:]),err(xy[:,2:],temp))
d=np.load('../full_budget/A_evaluation_points.npz');m=model(glob.glob('../full_budget/original/*.pt')[0])
for i in [7,8,9]:
 r,h=G[i];P=d[f'test_x{i}'];Y=d[f'test_u{i}'];ratio=r/.35
 x=P[P[:,3]<=ratio**2];y=Y[P[:,3]<=ratio**2];X=np.column_stack([.5+(x[:,:3]-.5)/ratio,x[:,3]/ratio**2])
 print('similarity',i,len(x),err(evaluate(m,x,i),y),err(ratio**2*evaluate(m,X,6),y),err(ratio**2*ref(X,6),y))
for i in [0,1,4]:
 x=np.full((1001,4),.5);x[:,3]=np.arange(1001)/1000
 y=ref(x,i,2);u=evaluate(m,x,i);x[0,3]=20
 th=.95*ref(x[:1],i,2)[0]
 def crossing(v):
  j=np.flatnonzero(v>=th)[0];return (j-1+(th-v[j-1])/(v[j]-v[j-1]))/1000
 print('heating',i,crossing(u),crossing(y))
