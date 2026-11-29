"""Reevaluate deposited final weights; no training or file overwrite by default."""
import argparse, json, hashlib, platform
from pathlib import Path
import numpy as np, torch, scipy
from .family import TRAIN, TRANSFER, Net, cloud_with_time, rel_l2, D_MEAN, D_STD
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=ROOT/'weights/e4_unified_spectral_gwn.pt')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args(); torch.set_num_threads(a.threads)
    net=Net(11); net.load_state_dict(torch.load(a.checkpoint,weights_only=True,map_location='cpu')); net.eval()
    rows=[]
    for group,geoms,n in [('training-family',TRAIN,15000),('transfer',TRANSFER,8000)]:
        for g in geoms:
            P=cloud_with_time(g,n,777,77); assert g.inside(P).all()
            e=rel_l2(net,g,P,g.exact(P)); row={'domain':g.name,'group':group,'n':n,'lambda1':g.lam1,'rel_l2_fraction':e,'rel_l2_percent':100*e,'descriptors':g.desc.tolist()}; rows.append(row); print(row,flush=True)
    d={'protocol':'fixed checkpoint; explicit physical membership; no training; space seed 777, time seed 77; unregularized relative L2','checkpoint_sha256':hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),'descriptor_mean':D_MEAN.tolist(),'descriptor_scale':D_STD.tolist(),'mean_percent':float(np.mean([r['rel_l2_percent'] for r in rows[:7]])),'results':rows,'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'scipy':scipy.__version__}}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as f: json.dump(d,f,ensure_ascii=False,indent=2)
if __name__=='__main__': main()
