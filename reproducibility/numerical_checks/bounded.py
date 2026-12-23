from fast import *
import sys,time
torch.set_num_threads(1)
def init(seed,k):
 torch.manual_seed(seed)
 layers=[torch.nn.Linear(a,b) for a,b in [(11,128)]+[(128,128)]*5+[(128,4)]]
 d={}
 for j,l in enumerate(layers):
  torch.nn.init.xavier_normal_(l.weight);torch.nn.init.zeros_(l.bias)
  for n,a in l.named_parameters():d[f'lin.{j}.{n}']=torch.nn.Parameter(a.detach()[:1].clone() if j==6 and k=='A' else a.detach().clone())
 w=torch.zeros(5,9);w[:,0]=2;d['w']=torch.nn.Parameter(w)
 return d
def jac(y,x):return torch.autograd.grad(y.sum(),x,create_graph=True)[0]
def residual(m,x,k):
 if k=='C':
  o=torch.cat([torch.zeros(1,4),torch.eye(4)*1e-4,-torch.eye(4)*1e-4])
  vs=predict(m,(x[None]+o[:,None]).flatten(0,1),0).reshape(9,len(x),-1)
  diff=(vs[1:5]-vs[5:])/2e-4
  u=diff[:,:,0].T;p=vs[0,:,1:];div=sum(diff[j,:,j+1] for j in range(3))
 else:
  x=x.detach().requires_grad_();vs=predict(m,x,0);u=jac(vs[:,0],x);p=u[:,:3] if k=='A' else vs[:,1:]
  div=sum(jac(p[:,j],x)[:,j] for j in range(3))
 eq=u[:,3]-.5*div-1
 return torch.column_stack((p-u[:,:3],eq)) if k!='A' else eq[:,None]
