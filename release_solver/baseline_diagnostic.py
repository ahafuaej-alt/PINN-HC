"""Reevaluate the recovered baseline checkpoint and perform reference projection.
This is a post-hoc diagnostic, not a deployable temperature correction.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np,torch
from .family import TRAIN, Net, tt, cloud_with_time
F=torch.nn.functional
ROOT=Path(__file__).resolve().parents[1]
class BaselineNet(Net):
    def mix(self,z,k):
        a=torch.softmax(self.w[k],0)
        return (a[0]*torch.sin(z)+a[1]*torch.cos(z)+a[2]*torch.tanh(z)+a[3]*torch.sigmoid(z)+a[4]*F.gelu(z)+a[5]*F.silu(z)+a[6]*F.mish(z)+a[7]*F.softplus(z)+a[8]*F.elu(z))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--checkpoint',type=Path,default=ROOT/'verification/source_records/spectral_representation/weights/e4_unified_ss.pt');a=p.parse_args();torch.set_num_threads(4)
    net=BaselineNet(8,width=32,depth=4);net.load_state_dict(torch.load(a.checkpoint,weights_only=True,map_location='cpu'));net.eval();rows=[]
    for g in TRAIN:
        P=cloud_with_time(g,15000,777,1); X=tt(P);w=g.w(X)
        with torch.no_grad():u=(X[:,3:4]*w*net(torch.cat([X,w,g.w_grad(X)],1))[:,:1]).numpy().ravel()
        ref=g.exact(P).ravel();norm=np.linalg.norm(ref);c=float(np.dot(u,ref)/np.dot(ref,ref));row={'domain':g.name,'n':len(P),'rel_l2':float(np.linalg.norm(u-ref)/norm),'scale_c':c,'profile_residual':float(np.linalg.norm(u-c*ref)/norm),'pearson_r':float(np.corrcoef(u,ref)[0,1])};rows.append(row);print(row,flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as out:json.dump({'protocol':'baseline fixed checkpoint, 15000/domain, space seed 777, time seed 1; no training','checkpoint_sha256':hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),'results':rows},out,ensure_ascii=False,indent=2)
if __name__=='__main__':main()
