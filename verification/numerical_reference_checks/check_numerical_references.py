# SPDX-License-Identifier: MIT
#
# MIT License
#
# Copyright (c) 2026 Daniil S. Belkin, Adnan F. Alhaj Hasan, Anastasia P. Koroleva
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import argparse, ast, json, math
from pathlib import Path
import numpy as np
import torch
from scipy.special import j0, j1, jn_zeros

parser = argparse.ArgumentParser()
parser.add_argument("--supplement", type=Path, required=True, help="Repository root containing the deposited notebook, cube source and checkpoint")
parser.add_argument("--out", type=Path, default=Path("new_convergence_and_fd_check.json"))
args = parser.parse_args()
nb = json.loads((args.supplement / "experiments/notebooks/cylinder_sphere_executed.ipynb").read_bytes())
A_COEFF=0.5
Q_SOURCE=1.
PI=math.pi
CYL=dict(cx=.5,cy=.5,R=.5,H=1.)
SPH=dict(cx=.5,cy=.5,cz=.5,R=.5)
_j0,_j1=j0,j1
def load_functions(src,names):
 tree=ast.parse(src)
 body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
 assert len(body)==len(names)
 exec(compile(ast.Module(body=body,type_ignores=[]),'reference functions','exec'),globals())
load_functions(''.join(nb['cells'][4]['source']),{'analytic'})
load_functions(''.join(nb['cells'][22]['source']),{'cyl_analytic_at','sph_analytic_at','_cyl_rz','_sph_r'})
rng=np.random.default_rng(42)
P=rng.random((2048,4))
P[:,3]=np.resize(np.array([.05,.1,.25,.5,1.]),len(P))
def cube(rows):
 return np.concatenate([analytic(*P[i:i+64].T,N=rows) for i in range(0,len(P),64)])
def cyl(rows):
 global _M_CYL,_N_CYL,_ALPHA,_J1A
 _M_CYL,_N_CYL=rows
 _ALPHA=jn_zeros(0,_M_CYL)
 _J1A=j1(_ALPHA)
 points=P[np.hypot(P[:,0]-.5,P[:,1]-.5)<.5]
 return np.concatenate([cyl_analytic_at(points[i:i+64]).ravel() for i in range(0,len(points),64)])
def sphere(rows):
 global _NM_SPH
 _NM_SPH=rows
 points=P[np.linalg.norm(P[:,:3]-.5,axis=1)<.5]
 return sph_analytic_at(points).ravel()
series={}
for name,fn,configs in [('cube',cube,[21,41,61,81]),('cylinder',cyl,[(12,8),(24,16),(36,24),(48,32)]),('sphere',sphere,[75,150,225,300])]:
 vals=[fn(c) for c in configs]
 series[name]=[{'truncation':config,'relative_l2_vs_finest':float(np.linalg.norm(v-vals[-1])/np.linalg.norm(vals[-1])),
                'points':len(v)} for config,v in zip(configs,vals)]
 print(name,series[name],flush=True)

from torch import nn
torch.set_num_threads(4)
torch.set_default_dtype(torch.float64)
F=torch.nn.functional
source=(args.supplement / 'experiments/train_cube_pinn.py').read_text(encoding='utf8')
tree=ast.parse(source)
wanted={'Net','compose','u0_field','S_field'}
body=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in wanted]
assert len(body)==len(wanted)
exec(compile(ast.Module(body=body,type_ignores=[]),'cube model routines','exec'),globals())
sd=torch.load(args.supplement / 'results/model_final.pt',map_location='cpu',weights_only=True)
net=Net(width=sd['lin.0.weight'].shape[0], depth=sd['w'].shape[0]).eval()
net.load_state_dict(sd)
X=torch.tensor(rng.uniform(.01,.99,(1024,4)),requires_grad=True)
def eval_fields(x):
 return compose(net,x)
u,px,py,pz=eval_fields(X)
exact=torch.stack([torch.autograd.grad(z.sum(),X,retain_graph=True)[0][:,i]
 for z,i in [(u,0),(u,1),(u,2),(u,3),(px,0),(py,1),(pz,2)]],dim=1).detach()
steps=[]
with torch.no_grad():
 for h in [1e-2,1e-3,5e-4,2e-4,1e-4,5e-5,1e-5,1e-6,1e-7]:
  delta=torch.eye(4)*h
  diffs=[tuple((a-b).ravel()/(2*h) for a,b in zip(eval_fields(X+v),eval_fields(X-v))) for v in delta]
  fd=torch.stack([diffs[i][0] for i in range(4)]+[diffs[i][i+1] for i in range(3)],dim=1)
  loss=float(torch.linalg.vector_norm(fd-exact)/torch.linalg.vector_norm(exact))
  steps.append({'h':h,'relative_l2_vs_autodiff':loss})
  print(h,loss,flush=True)
args.out.write_text(json.dumps({'provenance':'new verification; no retraining',
 'analytic_series':series,'finite_difference_derivatives_against_autodiff':steps},indent=2),encoding='utf8')
