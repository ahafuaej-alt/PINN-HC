import argparse,csv,hashlib,io,json,os,platform,sys,time,traceback
from pathlib import Path
import numpy as np, scipy, torch
P=argparse.ArgumentParser();P.add_argument('--baseline',action='store_true');P.add_argument('--train',action='store_true');args=P.parse_args()
if args.baseline==args.train: P.error('select one mode')
root=Path(__file__).resolve().parent
s=root/'original'/'train_family_pinn.py'; w=root/'original'/'e4_unified_spectral_gwn.pt'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(s)=='462189d3fc4ed9afc2e04bf4a870c735977ea1a3a3e491440a37663127646383'
assert sha(w)=='0f084e9a2103f23be55c650ea908dcb34960236f3575c3e25ee6f5c5fea54553'
def save(p,d):
 q=p.with_suffix(p.suffix+'.part');q.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');q.replace(p)
os.environ.pop('K1_SMOKE',None);os.environ['K1_OUT']=str(root/'scratch')
src=s.read_text('utf8').split('HELD = []',1)[0]
assert src.count('torch.zeros(depth, 4)')==src.count('torch.softmax(self.w[k], 0)')==1
src=src.replace('torch.zeros(depth, 4)','torch.zeros(depth, 9)').replace('torch.softmax(self.w[k], 0)','torch.softmax(self.w[k][:4], 0)')
ns={'__file__':str(s),'__name__':'official_revision_pinn'}
exec(compile(src,str(s),'exec'),ns)
assert torch.cuda.is_available() and 'RTX 3070' in torch.cuda.get_device_name(0), 'requires RTX 3070'
assert torch.get_default_dtype()==torch.float64
dev=ns['device']; train=ns['TRAIN']; trans=ns['TRANSFER']; tt=ns['tt']
def inside_short(P):
 return ((P[:,:2]-.5)**2).sum(axis=1)<.25
def member(P):return inside_short(P)&(P[:,2]>0)&(P[:,2]<.7)
short=trans[-1]
pr=np.random.default_rng(0).random((300000,4)); ok=member(pr)
V=float(ok.mean());short.desc=np.array([V,short.w_np(pr)[ok].mean(),V**(1/3)])
short.gfeat=tt(((short.desc-ns['D_MEAN'])/ns['D_STD']).reshape(1,-1))
def exact(g,p):return np.concatenate([g.exact(x).ravel() for x in np.array_split(p,max(1,(len(p)+255)//256))])
samples=root/'A_evaluation_points.npz'
if not samples.exists():
 data={}
 for j,g in enumerate(train+trans):
  if j<7:
   x=ns['cloud_with_time'](g,4000,321,9)
   data['val_x'+str(j)]=x;data['val_u'+str(j)]=exact(g,x)
  n=15000 if j<7 else 8000
  if g is short:
   rng=np.random.default_rng(777); xs=[];count=0
   while count<n:
    p=rng.random((int(n*2.5),3)); p=p[member(p)];xs.append(p);count+=len(p)
   x=np.column_stack([np.concatenate(xs)[:n],np.random.default_rng(77).random(n)])
   assert np.all(member(x))
  else:x=ns['cloud_with_time'](g,n,777,77)
  data['test_x'+str(j)]=x;data['test_u'+str(j)]=exact(g,x)
 np.savez_compressed(samples,**data)
data=dict(np.load(samples,allow_pickle=False))
assert np.all(member(data['test_x12']))
def values(kind,j):return (data[f'{kind}_x{j}'],data[f'{kind}_u{j}'])
def center():
 R=.5; ts=np.array([0.,.01,.1,1.,20.]); ps=np.column_stack([np.full((5,3),.5),ts])
 got=ns['sph_exact'](ps,R).ravel()
 n=np.arange(1,151);lam=ns['A']*(n*np.pi/R)**2
 limit=np.sum((2*ns['Q']*((-1.)**(n+1))/lam)*(-np.expm1(-np.outer(ts,lam))),axis=1)
 assert np.max(np.abs(got-limit))<1e-13 and abs(got[-1]-ns['Q']*R**2/(6*ns['A']))<1e-5
 return dict(times=ts.tolist(),series_error=float(np.max(np.abs(got-limit))),steady_error=float(abs(got[-1]-ns['Q']*R**2/(6*ns['A']))))
def rel(net,g,x,y,validation=False):
 with torch.no_grad():u=np.concatenate([ns['compose'](net,tt(p),g)[0].cpu().numpy().ravel() for p in np.array_split(x,max(1,(len(x)+2047)//2048))])
 norm=np.linalg.norm(y)
 if norm==0:raise ValueError('zero reference norm')
 return float(np.linalg.norm(u-y)/(norm+(1e-12 if validation else 0)))
def evalall(net):
 err=[rel(net,g,*values('test',i))*100 for i,g in enumerate(train+trans)]
 keys=['cube','cyl_R.50_H1','cyl_R.40_H1','cyl_R.30_H1','sphere_R.50','sphere_R.42','sphere_R.35','sphere_R.30','sphere_R.25','sphere_R.22','cyl_R.25_H1','cyl_R.20_H1','cyl_R.50_H.70']
 return dict(zip(keys+['mean_train7','mean_radius_transfer5','mean_transfer6'],err+[float(np.mean(err[:7])),float(np.mean(err[7:12])),float(np.mean(err[7:]))]))
def model():return ns['Net'](11,width=128,depth=5).to(dev)
meta={'gpu':torch.cuda.get_device_name(0),'vram_bytes':torch.cuda.get_device_properties(0).total_memory,'torch':torch.__version__,'cuda':torch.version.cuda,'numpy':np.__version__,'scipy':scipy.__version__,'python':sys.version,'os':platform.platform(),'cpu':platform.processor(),'dtype':'float64','deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'source_sha256':sha(s),'checkpoint_sha256':sha(w),'samples_sha256':sha(samples),'sphere_center':center()}
save(root/'A_environment.json',meta)
if args.baseline:
 net=model(); net.load_state_dict(torch.load(w,map_location=dev,weights_only=True),strict=True)
 e=evalall(net); status=abs(e['mean_train7']-.19)<=.02 and abs(e['cyl_R.50_H.70']-8.81)<=.12
 save(root/'A_baseline.json',{'status':'PASS' if status else 'MISMATCH','relative_l2_percent':e,'metadata':meta})
 print(json.dumps(e),flush=True);sys.exit(0 if status else 2)
audit=json.loads((root/'A_baseline.json').read_text(encoding='utf8'))
assert audit['status']=='PASS' and all(audit['metadata'][k]==meta[k] for k in ('checkpoint_sha256','source_sha256','samples_sha256'))
def val(net):return float(np.mean([rel(net,g,*values('val',j),validation=True) for j,g in enumerate(train)]))
def train_one(seed,folder):
 folder.mkdir(exist_ok=False); start=time.perf_counter()
 torch.manual_seed(seed);np.random.seed(seed);net=model()
 assert sum(p.numel() for p in net.parameters())==84657
 def sample():return [g.colloc(2500) for g in train]
 def write(row):
  row.update(seed=seed,seconds=time.perf_counter()-start)
  with (folder/'history.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
  print(json.dumps(row),flush=True)
 opt=torch.optim.Adam(net.parameters(),lr=.0016)
 scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=2000)
 for i in range(2000):
  if i%250==0:batches=sample()
  opt.zero_grad(); loss=ns['backward_all'](net,batches);opt.step();scheduler.step()
  if (i+1)%250==0:write(dict(stage='Adam',step=i+1,validation=val(net),loss=loss))
 batches=sample()
 opt2=torch.optim.LBFGS(net.parameters(),max_iter=300,history_size=100,line_search_fn='strong_wolfe',tolerance_grad=1e-16,tolerance_change=1e-16)
 neval=0
 def closure():
  nonlocal neval
  neval+=1;opt2.zero_grad();return torch.tensor(ns['backward_all'](net,batches))
 best=float('inf');bad=0;best_j=0
 for j in range(1,31):
  loss=float(opt2.step(closure));hv=val(net)
  if hv<best-1e-4:
   best=hv;bad=0;best_j=j
   torch.save(net.state_dict(),folder/'best.pt.part');(folder/'best.pt.part').replace(folder/'best.pt')
  else:bad+=1
  steps=opt2.state[next(iter(net.parameters()))].get('n_iter',0)
  write(dict(stage='LBFGS',chunk=j,iterations=steps,closures=neval,validation=hv,loss_start=loss,selected=j==best_j))
  if bad>=6:break
 net.load_state_dict(torch.load(folder/'best.pt',map_location=dev,weights_only=True),strict=True)
 e=evalall(net)
 save(folder/'result.json',{'seed':seed,'errors_percent':e,'selected_chunk':best_j,'best_validation_fraction':best,'adam_steps':2000,'lbfgs_chunks':j,'lbfgs_iterations':steps,'closure_calls':neval,'elapsed_seconds':time.perf_counter()-start})
 return e
seeds=(42,137,2026); outcomes={}; failures={}
for seed in seeds:
 folder=root/f'seed_{seed}'
 try:
  outcomes[seed]=train_one(seed,folder)
 except Exception:
  failures[seed]=traceback.format_exc();print(failures[seed],flush=True)
 save(root/'A_queue_state.json',{'completed':list(outcomes),'failed':failures,'planned':seeds,'terminal':False})
if outcomes:
 keys=list(next(iter(outcomes.values())))
 with (root/'A_errors.csv').open('w',encoding='utf-8-sig',newline='') as f:
  cw=csv.writer(f);cw.writerow(['domain','original_checkpoint_percent',*(f'seed_{s}_percent' for s in seeds),'mean_percent','sample_sd_pp','N'])
  for key in keys:
   vals=[o[key] for o in outcomes.values()]
   cw.writerow([key,audit['relative_l2_percent'][key],*[outcomes[s][key] if s in outcomes else '' for s in seeds],np.mean(vals),np.std(vals,ddof=1) if len(vals)>1 else '',len(vals)])
save(root/'A_queue_state.json',{'completed':list(outcomes),'failed':failures,'planned':seeds,'terminal':True})
sys.exit(1 if failures else 0)

