from bounded import *
torch.set_num_threads(1)
k=sys.argv[1];s=42;m=init(s,k)
p=np.random.default_rng(777).random((15000,4));y=ref(p,0)
v=np.random.default_rng(1701).random((1000,4));vy=ref(v,0)
o=torch.optim.Adam(m.values(),lr=.0016);lr=torch.optim.lr_scheduler.CosineAnnealingLR(o,300);rng=np.random.default_rng(s)
t=time.time()
with open('instrument_'+k+'.csv','w') as f:
 w=csv.writer(f);w.writerow(['step_before_update']+(['pde'] if k=='A' else ['x','y','z','pde'])+['validation_pct_at_same_state'])
 for j in range(300):
  if j%250==0:
   x=torch.tensor(rng.random((2500,4)));x[:1250,3]**=2
  o.zero_grad();L=0
  for block in x.split(500 if k=='A' else 1250):
   part=residual(m,block,k).square().sum(0)/len(x);part.sum().backward();L=L+part.detach()
  with torch.no_grad():val=err(evaluate(m,v,0),vy) if j%10==0 else ''
  w.writerow([j,*L.tolist(),val]);f.flush();o.step();lr.step()
  if j%50==0:print(k,j,val,time.time()-t,flush=True)
 with torch.no_grad():
  w.writerow([300,*(['']*len(L)),err(evaluate(m,v,0),vy)])
  u=evaluate(m,p,0);base=evaluate(model(f'../gpu_benchmark/gpu_results/{k}_42/model.pt'),p,0)
  print('test percent',err(u,y),'archived',err(base,y),'field discrepancy percent',err(u,base))
