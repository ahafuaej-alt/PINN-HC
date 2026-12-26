"""Requested experiments. No training occurs on import. Requires explicit mode."""
import argparse, csv, datetime, hashlib, math, os, platform, subprocess, sys, time, traceback, zipfile
from pathlib import Path
from protocol import *

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'source'
def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',required=True,choices=('smoke','full','ablation','all'))
    p.add_argument('--output-root',type=Path,default=ROOT/'outputs')
    p.add_argument('--allow-other-gpu',action='store_true',help='Use non-RTX-3070 CUDA device; report hardware difference.')
    p.add_argument('--cpu-smoke',action='store_true',help='CPU diagnostic only, never trains scientific runs.')
    a=p.parse_args()
    if a.cpu_smoke and a.mode!='smoke': p.error('--cpu-smoke only with --mode smoke')
    return a
def tensor_digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def model_digest(net,linear=True):
    entries=[(k,tensor_digest(v)) for k,v in net.state_dict().items() if not linear or k.startswith('lin.')]
    return hashlib.sha256(json.dumps(entries,separators=(',',':')).encode()).hexdigest()
def clone_state(net):
    return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
def save_pt(path,state):
    tmp=path.with_name(path.name+'.part')
    torch.save(state,tmp);tmp.replace(path)
def revision_setup(args,root):
    global torch,np,ns,device,geoms,original_compose,Net,Variant
    import numpy as np
    import scipy
    import torch
    if not args.cpu_smoke:
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise RuntimeError('Exactly one visible CUDA device required. Select it with CUDA_VISIBLE_DEVICES.')
        if torch.cuda.get_device_name(0)!='NVIDIA GeForce RTX 3070' and not args.allow_other_gpu:
            raise RuntimeError('RTX 3070 expected; use --allow-other-gpu only if approved.')
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.backends.cudnn.benchmark=False
    os.environ.pop('K1_SMOKE',None)
    os.environ['K1_OUT']=str(root/'scratch')
    s=(SRC/'train_family_pinn.py').read_text(encoding='utf-8')
    s,marker,_=s.partition('HELD = []')
    if not marker: raise RuntimeError('Cannot isolate archived trainer definitions')
    if s.count('torch.zeros(depth, 4)')!=1 or s.count('torch.softmax(self.w[k], 0)')!=1:
        raise RuntimeError('Unexpected archived model source')
    s=s.replace('torch.zeros(depth, 4)','torch.zeros(depth, 9)').replace('torch.softmax(self.w[k], 0)','torch.softmax(self.w[k][:4], 0)')
    # Only import definitions, no original optimizer/training body.
    if args.cpu_smoke: s=s.replace('torch.device("cuda" if torch.cuda.is_available() else "cpu")','torch.device("cpu")')
    ns={'__file__':str(SRC/'train_family_pinn.py'),'__name__':'round2_archived_definitions'}
    exec(compile(s,str(SRC/'train_family_pinn.py'),'exec'),ns)
    device=ns['device']; geoms=ns['TRAIN']+ns['TRANSFER']; Net=ns['Net']; original_compose=ns['compose']
    # Preserve the corrected changed-height cylinder membership and descriptor recipe from Series A.
    short=geoms[-1]
    pr=np.random.default_rng(0).random((300000,4))
    ok=member_short(pr)
    v=float(ok.mean());short.desc=np.array([v,short.w_np(pr)[ok].mean(),v**(1/3)])
    short.gfeat=ns['tt'](((short.desc-ns['D_MEAN'])/ns['D_STD']).reshape(1,-1))
    # Basis comparison uses equal initial sine probability, not equal sine logit.
    # In 4-function arm p_sin=exp(2)/(exp(2)+3). For 9 functions, exp(logit)=exp(2)*8/3.
    class Variant(Net):
        def __init__(self,arm):
            super().__init__(11,width=128,depth=5)
            self.arm=arm
            self.desc,self.basis,self.learn,self.normalize=ARMS[arm]
            with torch.no_grad():
                self.w.zero_()
                self.w[:,0]=2.0+(math.log(8/3) if self.basis==9 else 0.0)
            self.w.requires_grad_(self.learn)
        def mix(self,z,k):
            if self.basis==4:
                return super().mix(z,k)
            a=torch.softmax(self.w[k],0)
            F=torch.nn.functional
            # The exact historical nine-function basis (matched sine mass initialization).
            return (a[0]*torch.sin(z)+a[1]*torch.cos(z)+a[2]*torch.tanh(z)+a[3]*torch.sigmoid(z)
                    +a[4]*F.gelu(z)+a[5]*F.silu(z)+a[6]*F.mish(z)+a[7]*F.softplus(z)+a[8]*F.elu(z))
    def compose(net,X,g):
        if not isinstance(net,Variant): return original_compose(net,X,g)
        # Match the archived arithmetic for D1_A4: same physical coordinates, envelope and residual.
        inp=ns['net_input'](X,g)
        if not net.normalize:
            inp=torch.cat([inp[:,:5],g.w_grad(X),inp[:,8:]],1)
        if not net.desc:
            inp=torch.cat([inp[:,:8],torch.zeros_like(inp[:,8:])],1)
        raw=net(inp)
        rise=1.0-torch.exp(-ns['A']*g.lam1*X[:,3:4])
        u=(ns['Q']/(ns['A']*g.lam1))*rise*g.w(X)*raw[:,0:1]
        return u,raw[:,1:2],raw[:,2:3],raw[:,3:4]
    ns['compose']=compose
    # Record actual environment (no device identifiers or private path).
    try:
        driver=subprocess.run(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],capture_output=True,text=True,timeout=10).stdout.strip()
    except Exception: driver=''
    dump(root/'environment.json',dict(python=sys.version,os=platform.system(),os_release=platform.release(),cpu=platform.processor(),torch=torch.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,vram_bytes=torch.cuda.get_device_properties(0).total_memory if device.type=='cuda' else None,
        driver=driver or None,numpy=np.__version__,scipy=scipy.__version__,dtype=str(torch.get_default_dtype()),threads=torch.get_num_threads(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),mode=args.mode,source_sha256=SOURCE_HASHES,
        script_sha256={p.name:sha(p) for p in (ROOT/'run_revision.py',ROOT/'protocol.py',ROOT/'verify_results.py')}))
def member_short(P):
    return (((P[:,:2]-.5)**2).sum(axis=1)<.25)&(P[:,2]>0)&(P[:,2]<.7)
def load_evaluation(smoke):
    global eval_data
    z=np.load(SRC/'A_evaluation_points.npz',allow_pickle=False)
    eval_data={}
    for kind,ngeoms in [('val',7),('test',13)]:
        for j in range(ngeoms):
            x=z[f'{kind}_x{j}']; y=z[f'{kind}_u{j}']
            n=4000 if kind=='val' else 15000 if j<7 else 8000
            assert x.shape==(n,4) and y.shape==(n,)
            assert np.isfinite(x).all() and np.isfinite(y).all() and np.linalg.norm(y)>0
            assert ((x>=0)&(x<=1)).all()
            assert (member_short(x) if j==12 else geoms[j].inside(x[:,:3])).all()
            if smoke: x,y=x[:128],y[:128]
            eval_data[kind,j]=(ns['tt'](x),y)
    z.close()
def rel(net,j,kind):
    x,y=eval_data[kind,j]
    with torch.no_grad():
        u=torch.cat([ns['compose'](net,v,geoms[j])[0] for v in x.split(2048)]).cpu().numpy().ravel()
    return float(np.linalg.norm(u-y)/(np.linalg.norm(y)+(1e-12 if kind=='val' else 0)))
def val(net): return float(np.mean([rel(net,j,'val') for j in range(7)]))
def test(net):
    v=[100*rel(net,j,'test') for j in range(13)]
    return dict(zip(DOMAINS+('mean_train7','mean_radius_transfer5','mean_transfer6'),v+[float(np.mean(v[:7])),float(np.mean(v[7:12])),float(np.mean(v[7:]))]))
def baseline(root):
    # Full evaluation (never truncated), compare frozen checkpoint with archived values.
    load_evaluation(False)
    model=Net(11,width=128,depth=5).to(device)
    model.load_state_dict(torch.load(SRC/'e4_unified_spectral_gwn.pt',map_location=device,weights_only=True),strict=True)
    got=test(model); want=json.loads((SRC/'archived_baseline.json').read_text())['relative_l2_percent']
    diff={k:got[k]-want[k] for k in want}
    passed=all(abs(v)<= (.12 if k=='cyl_R.50_H.70' else .02) for k,v in diff.items())
    dump(root/'baseline_check.json',dict(passed=passed,errors_percent=got,archived_percent=want,differences_pp=diff,tolerance_pp=.02,short_cylinder_tolerance_pp=.12))
    if not passed: raise RuntimeError('Frozen checkpoint replay differed; do not train. Return baseline_check.json.')
def newnet(seed,arm=None):
    torch.manual_seed(seed); np.random.seed(seed)
    n=(Net(11,width=128,depth=5) if arm is None else Variant(arm)).to(device)
    assert sum(p.numel() for p in n.parameters())==84657
    return n
def loss_components(net,batches,backward):
    """Keep the original term order and one-domain-at-a-time backward; record detached MSEs."""
    totals=[]; parts=[]
    if len(batches)!=7: raise ValueError('Seven batches required')
    with torch.set_grad_enabled(backward):
        for g,X in zip(geoms[:7],batches):
            e=ns['residual'](net,X,g)
            c=[(v**2).mean() for v in e]
            L=c[0]+c[1]+c[2]+c[3]
            if backward: L.backward()
            totals.append(float(L.detach()))
            parts.append(torch.stack([v.detach() for v in c]))
    by=torch.stack(parts).cpu().numpy().tolist()
    s=[sum(r[i] for r in by) for i in range(4)]
    result=dict(objective=sum(totals),components_by_domain=by,component_sums=s)
    check_components(result)
    return result
def full_batches(seed,cfg):
    # Same legacy NumPy RNG stream as Series A; initialization of the model does not consume NumPy RNG.
    np.random.seed(seed)
    return [[g.colloc(cfg['ncoll']) for g in geoms[:7]] for _ in range(math.ceil(cfg['adam']/cfg['resample'])+1)]
def reduced_batches(seed,cfg):
    # Same PCG64 recipe as previous four-arm study, separate paired protocol.
    rng=np.random.default_rng(seed)
    def cloud(g):
        n=cfg['ncoll'];p=[];count=0
        while count<n:
            x=rng.random((max(64,int(n*2.5)),3));x=x[g.inside(x)];p.append(x);count+=len(x)
        x=np.concatenate(p)[:n]; t=rng.random(n);t[:n//2]**=2
        return ns['tt'](np.column_stack([x,t]))
    return [[cloud(g) for g in geoms[:7]] for _ in range(math.ceil(cfg['adam']/cfg['resample'])+1)]
def save_batches(path,batches):
    data={f'b{i:02d}_d{j:02d}':t.detach().cpu().numpy() for i,b in enumerate(batches) for j,t in enumerate(b)}
    np.savez_compressed(path,**data)
    return [[tensor_digest(t) for t in b] for b in batches]
def checks(root):
    # Check exact baseline forwards, gradients, sum of terms, and no descriptor leakage.
    n=newnet(42); m=newnet(42,'D1_A4'); m.load_state_dict(n.state_dict())
    b=full_batches(42,SMOKE)[0]
    with torch.no_grad():
        fc=max(float((x-y).abs().max()) for g,X in zip(geoms,b) for x,y in zip(original_compose(n,X,g),ns['compose'](m,X,g)))
    a0=ns['backward_all'](n,b); r=loss_components(m,b,True)
    gd=max(float((p.grad-q.grad).abs().max()) for p,q in zip(n.parameters(),m.parameters()))
    if fc>1e-13 or gd>1e-10 or abs(a0-r['objective'])>1e-11: raise RuntimeError('Original vs instrumented residual/gradient mismatch')
    for arm in ARMS:
        model=newnet(42,arm)
        assert model_digest(model)==model_digest(n)
        k=4 if model.basis==4 else 9
        expected=math.exp(2)/(math.exp(2)+3)
        assert abs(float(torch.softmax(model.w[0,:k],0)[0].detach())-expected)<1e-13
        x=ns['tt']([[.5,.5,.5,0.],[0.,.5,.5,.4]])
        assert float(ns['compose'](model,x,geoms[0])[0].abs().max().detach())<1e-14
        if not model.desc:
            old=geoms[0].gfeat
            with torch.no_grad():
                y=ns['compose'](model,b[0],geoms[0])[0]
                geoms[0].gfeat=old+100
                y2=ns['compose'](model,b[0],geoms[0])[0]
                geoms[0].gfeat=old
                assert torch.equal(y,y2)
        loss_components(model,b,True)
        if not model.learn: assert model.w.grad is None
        if not model.desc: assert float(model.lin[0].weight.grad[:,8:].abs().max())==0
    dump(root/'instrumentation_checks.json',dict(passed=True,forward_max_abs=fc,gradient_max_abs=gd,original_objective=a0,instrumented_objective=r['objective'],
         equal_linear_weight_hashes=True,matched_sine_probability=True,descriptor_mask_invariance=True,fixed_logits_no_gradient=True,sampled_hard_conditions=True))
def run_one(folder,seed,arm,cfg,batches,batch_hash,smoke):
    folder.mkdir(); start=time.perf_counter()
    net=newnet(seed,arm)
    linear=model_digest(net); initial=model_digest(net,False)
    save_pt(folder/'initial.pt',clone_state(net))
    params=[p for p in net.parameters() if p.requires_grad]
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
    opt=torch.optim.Adam(params,lr=.0016)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg['adam'])
    eventfile=folder/'loss_events.jsonl'
    records=[]
    def record(event,d,**kw):
        append(eventfile,dict(event=event,seconds=time.perf_counter()-start,**kw,**d))
    for i in range(cfg['adam']):
        bi=i//cfg['resample']; b=batches[bi]
        opt.zero_grad()
        d=loss_components(net,b,True)
        record('adam_pre_update',d,completed_updates=i,batch=bi)
        opt.step();sch.step()
        if (i+1)%cfg['resample']==0 or i+1==cfg['adam']:
            post=loss_components(net,b,False);v=val(net)
            state=f'adam_{i+1:04d}.pt'
            if arm is None: save_pt(folder/state,clone_state(net))
            record('adam_post_update',post,completed_updates=i+1,batch=bi,validation_fraction=v,checkpoint=state if arm is None else None)
            print(f'{folder.name}: Adam {i+1}/{cfg["adam"]} val={100*v:.5g}%',flush=True)
    adam_seconds=time.perf_counter()-start
    b=batches[-1]
    lb=torch.optim.LBFGS(params,max_iter=cfg['lbfgs'],history_size=100,line_search_fn='strong_wolfe',tolerance_grad=1e-16,tolerance_change=1e-16)
    calls=0;best=math.inf;bad=0;selected=0
    lb_start=time.perf_counter()
    for block in range(1,cfg['blocks']+1):
        block_calls=0;first=None
        def closure():
            nonlocal calls,block_calls,first
            calls+=1;block_calls+=1;lb.zero_grad()
            d=loss_components(net,b,True)
            if block_calls==1: first=d['objective']
            # Trial evaluations are NOT accepted optimizer iterations.
            record('lbfgs_closure',d,block=block,closure_call=calls,call_in_block=block_calls,batch=len(batches)-1)
            return torch.tensor(d['objective'])
        returned=float(lb.step(closure))
        if not math.isclose(returned,first,rel_tol=1e-12,abs_tol=1e-14): raise RuntimeError('L-BFGS first-closure return mismatch')
        step=int(lb.state[params[0]].get('n_iter',0)); v=val(net)
        end=loss_components(net,b,False)
        if v<best-1e-4:
            best=v;selected=block;bad=0;save_pt(folder/'best.pt',clone_state(net))
        else: bad+=1
        state=f'lbfgs_{block:02d}.pt'
        if arm is None: save_pt(folder/state,clone_state(net))
        record('lbfgs_block_end',end,block=block,iterations=step,closure_calls=calls,validation_fraction=v,
            loss_start=returned,selected=block==selected,batch=len(batches)-1,checkpoint=state if arm is None else None)
        records.append(dict(block=block,iterations=step,closures=calls,validation_fraction=v,selected=block==selected))
        print(f'{folder.name}: L-BFGS {block}/{cfg["blocks"]} val={100*v:.5g}%',flush=True)
        if cfg['patience'] is not None and bad>=cfg['patience']:break
    lb_seconds=time.perf_counter()-lb_start
    save_pt(folder/'last.pt',clone_state(net))
    net.load_state_dict(torch.load(folder/'best.pt',map_location=device,weights_only=True),strict=True)
    r=dict(seed=seed,arm=arm or 'full',smoke=smoke,config=cfg,errors_percent=test(net),selected_block=selected,
           best_validation_fraction=best,adam_steps=cfg['adam'],lbfgs_blocks=block,lbfgs_iterations=step,
           closure_calls=calls,lbfgs_history=records,common_linear_init_sha256=linear,initial_state_sha256=initial,
           batch_sha256=batch_hash,evaluation_sha256=SOURCE_HASHES['A_evaluation_points.npz'],
           stored_parameters=sum(p.numel() for p in net.parameters()),optimizer_parameters=sum(p.numel() for p in params),
           adam_seconds=adam_seconds,lbfgs_seconds=lb_seconds,elapsed_seconds=time.perf_counter()-start,
           peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None,
           activation_logits=net.w.detach().cpu().numpy().tolist())
    check_errors(r);dump(folder/'result.json',r)
    return r
def finalize(root,status):
    dump(root/'STATUS.json',status)
    print(status,flush=True)
    # Include partial failure evidence. No output file overwrites old runs.
    files=sorted(p for p in root.rglob('*') if p.is_file() and p.name!='RESULT_MANIFEST.tsv')
    with (root/'RESULT_MANIFEST.tsv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['path','bytes','sha256'])
        for p in files:w.writerow([p.relative_to(root).as_posix(),p.stat().st_size,sha(p)])
    archive=root.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file(): z.write(p,p.relative_to(root).as_posix())
    print('RETURN THIS ZIP:',archive,flush=True)
def main():
    args=parse()
    verified_sources(SRC)
    root=args.output_root.resolve()/('round2_'+args.mode+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    root.mkdir(parents=True,exist_ok=False)
    status=dict(status='RUNNING',mode=args.mode,smoke=args.mode=='smoke',completed=[])
    dump(root/'STATUS.json',status)
    try:
        revision_setup(args,root);baseline(root);checks(root)
        smoke=args.mode=='smoke'
        load_evaluation(smoke)
        if args.mode in ('all','ablation','smoke'):
            cfg=SMOKE if smoke else REDUCED
            all_results=[]
            for seed in ((42,) if smoke else SEEDS):
                b=reduced_batches(seed,cfg);h=save_batches(root/f'paired_batches_seed{seed}.npz',b)
                paired=[]
                for arm in ARMS:
                    r=run_one(root/f'ablation_{seed}_{arm}',seed,arm,cfg,b,h,smoke)
                    paired.append(r);all_results.append(r)
                    status['completed'].append(f'ablation_{seed}_{arm}');dump(root/'STATUS.json',status)
                assert len({r['common_linear_init_sha256'] for r in paired})==1
                assert all(r['batch_sha256']==h for r in paired)
            if not smoke:
                a,b,c=paired_summary(all_results)
                write_csv(root/'ablation_individual.csv',a);write_csv(root/'ablation_summary.csv',b);write_csv(root/'ablation_contrasts.csv',c)
        if args.mode in ('all','full','smoke'):
            cfg=SMOKE if smoke else FULL
            b=full_batches(FULL_SEED,cfg);h=save_batches(root/'full_batches.npz',b)
            run_one(root/'full_seed42',FULL_SEED,None,cfg,b,h,smoke)
            status['completed'].append('full_seed42');dump(root/'STATUS.json',status)
        status['status']='SMOKE_COMPLETE' if smoke else 'NUMERICAL_COMPLETE'
        from verify_results import validate
        validate(root,manifest=False,expected_status=status['status'])
    except BaseException:
        status['status']='FAILED';status['traceback']=traceback.format_exc()
        finalize(root,status);raise
    finalize(root,status)
if __name__=='__main__':main()
