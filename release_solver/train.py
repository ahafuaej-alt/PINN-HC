"""Train a new seven-domain model with the recorded nominal configuration.
New runs are not identical historical runs. Existing checkpoints are never overwritten.
"""
import argparse,json,math,time
from pathlib import Path
import numpy as np,torch
from . import family as f

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--fd-step',type=float,default=1e-4);p.add_argument('--smoke',action='store_true');p.add_argument('--threads',type=int,default=4);a=p.parse_args()
    if not math.isfinite(a.fd_step) or a.fd_step<=0:p.error('--fd-step must be finite and positive')
    if a.out.exists():p.error('Choose a new output directory; existing results are not overwritten')
    if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA is unavailable')
    f.device=torch.device('cuda' if a.device=='cuda' or a.device=='auto' and torch.cuda.is_available() else 'cpu');torch.set_num_threads(a.threads)
    for g in f.TRAIN+f.TRANSFER:g.gfeat=g.gfeat.to(f.device)
    torch.manual_seed(42);np.random.seed(42)
    width,depth,n,adam,chunk,maxchunks,patience,val_n=(16,2,64,2,2,1,1,64) if a.smoke else (128,5,2500,2000,300,30,6,4000)
    a.out.mkdir(parents=True,exist_ok=False);net=f.Net(11,width=width,depth=depth).to(f.device);cfg=dict(width=width,hidden_layers=depth+1,collocation_per_domain=n,adam_steps=adam,lbfgs_chunk_max_iter=chunk,lbfgs_max_chunks=maxchunks,patience=patience,lr=.0016,fd_step=a.fd_step,seed=42,device=str(f.device),smoke=a.smoke)
    vals=[]
    for g in f.TRAIN:
        P=f.cloud_with_time(g,val_n,321,9);vals.append((g,P,g.exact(P)))
    def held():return float(np.mean([f.rel_l2(net,g,P,U,validation=True) for g,P,U in vals]))
    def sample():return [g.colloc(n) for g in f.TRAIN]
    def accum(bs):
        tot=0.
        for g,X in zip(f.TRAIN,bs):
            loss=sum(e.square().mean() for e in f.residual(net,X,g,a.fd_step));loss.backward();tot+=float(loss.detach())
        return tot
    opt=torch.optim.Adam(net.parameters(),lr=.0016);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=adam);t0=time.time();trace=[]
    for i in range(adam):
        if i%250==0:bs=sample()
        opt.zero_grad();accum(bs);opt.step();sch.step()
        if (i+1)%500==0 or i+1==adam:trace.append({'stage':'Adam','iteration':i+1,'validation':held()})
    bs=sample();opt2=torch.optim.LBFGS(net.parameters(),max_iter=chunk,history_size=100,line_search_fn='strong_wolfe',tolerance_grad=1e-16,tolerance_change=1e-16)
    def closure():opt2.zero_grad();return torch.tensor(accum(bs),dtype=torch.float64,device=f.device)
    best,bad=float('inf'),0
    for i in range(maxchunks):
        opt2.step(closure);hv=held();selected=hv<best-1e-4
        if selected:best,bad=hv,0;torch.save(net.state_dict(),a.out/'model.pt')
        else:bad+=1
        trace.append({'stage':'L-BFGS','chunk':i+1,'nominal_iteration_cap':(i+1)*chunk,'validation':hv,'selected':selected});print(trace[-1],flush=True)
        if bad>=patience:break
    (a.out/'training_record.json').write_text(json.dumps({'configuration':cfg,'validation_trace':trace,'elapsed_s':time.time()-t0,'provenance':'new training; smoke runs are not scientific accuracy results' if a.smoke else 'new training; not historical result'},indent=2));print('Saved new run:',a.out)
if __name__=='__main__':main()
