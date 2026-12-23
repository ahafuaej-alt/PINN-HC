from fast import *
torch.set_num_threads(1)
def points(i,n=5000):
 rng=np.random.default_rng(83290+i);a=[]
 while sum(map(len,a))<n:
  p=rng.random((n*3,4));a.append(p[geo(torch.tensor(p),i)[3].numpy()])
 return np.concatenate(a)[:n]
ms=[model(f) for f in sorted(glob.glob('../full_budget/*/*.pt'))]
rows=[]
for i in range(13):
 p=points(i);y=ref(p,i,2)
 rows.append([i,*[err(evaluate(m,p,i),y) for m in ms]])
print('fresh test rows',rows)
v=np.array(rows)[:,1:]
print('fresh means',v[:7].mean(0),v[7:12].mean(0),v[7:].mean(0),v[12])
np.savetxt('new_samples.csv',rows,delimiter=',',header='domain_index,base,137,2026,42')
# Blind physical checks at each selected checkpoint, independent of training logs.
with open('residuals.csv','w') as f:
 w=csv.writer(f);w.writerow(['model','domain','N','rx_mse','ry_mse','rz_mse','pde_mse','direct_pde_mse','max_boundary','max_initial'])
 for name,m in zip(['original','137','2026','42'],ms):
  for i in range(7):
   p=points(i,512);X=torch.tensor(p).requires_grad_();v=predict(m,X,i)
   def grad(y):return torch.autograd.grad(y.sum(),X,create_graph=True)[0]
   d=grad(v[:,0]);mix=d[:,3]-.5*sum(grad(v[:,j+1])[:,j] for j in range(3))-1
   direct=d[:,3]-.5*sum(grad(d[:,j])[:,j] for j in range(3))-1
   l=torch.column_stack((v[:,1:]-d[:,:3],mix,direct)).square().mean(0).detach().numpy()
   p0=p.copy();p0[:,3]=0;ic=abs(evaluate(m,p0,i)).max()
   r,h=G[i];b=p.copy()
   if not r:
    for j in range(6):b[j::6,j//2]=j%2
   elif h:
    rr=b[:,:2]-.5;b[:,:2]=.5+r*rr/np.linalg.norm(rr,axis=1)[:,None]
    for j in [0,1]:b[j::3]=p[j::3];b[j::3,2]=j
   else:
    rr=b[:,:3]-.5;b[:,:3]=.5+r*rr/np.linalg.norm(rr,axis=1)[:,None]
   bc=abs(evaluate(m,b,i)).max();w.writerow([name,i,len(p),*l,bc,ic])
