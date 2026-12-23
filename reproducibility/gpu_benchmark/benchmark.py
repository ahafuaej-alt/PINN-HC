import argparse, ast, csv, ctypes, hashlib, json, math, os, platform, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy.special import j0 as _j0, j1 as _j1, jn_zeros

P=argparse.ArgumentParser()
P.add_argument('--source',type=Path,required=True); P.add_argument('--out',type=Path,required=True)
P.add_argument('--device',default='cuda:0'); P.add_argument('--smoke',action='store_true')
P.add_argument('--worker',choices=['A','B','C']); P.add_argument('--seed',type=int)
P.add_argument('--control',action='store_true'); P.add_argument('--extra-8000',action='store_true')
args=P.parse_args()
if not (args.worker or args.control):
    args.out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ); env['TEMP']=env['TMP']=str(args.out.resolve())
    opts=[sys.executable,__file__,'--source',str(args.source.resolve()),'--device',args.device]+(['--smoke'] if args.smoke else [])+(['--extra-8000'] if args.extra_8000 else [])
    def launch(label,extra):
        dest=args.out/label; dest.mkdir()
        with (dest/'run.log').open('w',encoding='utf-8') as log:
            rc=subprocess.call(opts+['--out',str(dest.resolve())]+extra,env=env,stdout=log,stderr=subprocess.STDOUT)
        print(label,rc,flush=True); return rc
    if launch('control',['--control']): sys.exit('AD/FD parity failed')
    summary=[]; raw=[]
    for seed in ([42] if args.smoke else [42,137,2026]):
        for kind in 'ABC':
            label=f'{kind}_{seed}'; rc=launch(label,['--worker',kind,'--seed',str(seed)])
            dest=args.out/label
            if (dest/'summary.json').is_file():
                rows=json.loads((dest/'summary.json').read_text())
                if rc: rows.append(dict(variant=kind,seed=seed,phase='worker',status=f'FAILED_{rc}'))
                summary.extend(rows)
            else: summary.append(dict(variant=kind,seed=seed,phase='worker',status=f'FAILED_{rc}'))
            if (dest/'raw.json').is_file(): raw.extend(json.loads((dest/'raw.json').read_text()))
    for name,rows in [('B_benchmark.csv',summary),('B_raw.csv',raw)]:
        keys=list(dict.fromkeys(k for row in rows for k in row))
        with (args.out/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
    sys.exit(any(str(r.get('status','')).startswith('FAILED') for r in summary))

torch.set_default_dtype(torch.float64); torch.set_num_threads(1 if args.smoke else 2)
A,Q,PI=0.5,1.0,math.pi
FD_H=1e-4; device=torch.device(args.device); F=torch.nn.functional
if not args.smoke and not args.control and device.type!='cuda': sys.exit('Full benchmark requires GPU')
source=args.source.read_bytes(); tree=ast.parse(source.decode('utf-8-sig'))
needed={'cube_exact','Net'}
nodes=[n for n in tree.body if getattr(n,'name',None) in needed]
assert {n.name for n in nodes}==needed
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(args.source),'exec'))
class MatchedNet(Net):
    def __init__(self,*a,**k):
        super().__init__(*a,**k)
        with torch.no_grad(): self.w=torch.nn.Parameter(torch.nn.functional.pad(self.w,(0,5)))
    def mix(self,z,k):
        a=torch.softmax(self.w[k,:4],0)
        return a[0]*torch.sin(z)+a[1]*torch.cos(z)+a[2]*torch.tanh(z)+a[3]*F.gelu(z)
width=12 if args.smoke else 128; depth=5
lam=3*PI**2
# Cube descriptors from original family: reproduce Monte Carlo geometry measures via original AST.
needed={'tt','Geom','cube','cylinder','sphere','descriptors'}
nodes=[n for n in tree.body if getattr(n,'name',None) in needed]
assert {n.name for n in nodes}==needed
CTR=.5; J01=float(jn_zeros(0,1)[0])
cyl_exact=sph_exact=lambda *_:None
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(args.source),'exec'))
geo=cube(); family=[geo,cylinder(.5),cylinder(.4),cylinder(.3),sphere(.5),sphere(.42),sphere(.35)]
ds=np.array([descriptors(g) for g in family]); feat=torch.tensor((ds[0]-ds.mean(0))/(ds.std(0)+1e-9),device=device)
def features(x):
    w=geo.w(x); g=geo.w_grad(x)/math.sqrt(lam)
    return torch.cat((x,w,g,feat.expand(len(x),-1)),1)
def compose(n,x):
    r=n(features(x))
    return (Q/(A*lam))*(1-torch.exp(-A*lam*x[:,3:4]))*geo.w(x)*r[:,0:1], r[:,1:]
def jac(y,x,create=True):
    return torch.autograd.grad(y.sum(),x,create_graph=create,retain_graph=True)[0]
def differential(n,x,kind,weight_graph=True):
    if kind!='C':
        x=x.detach().requires_grad_(True); u,p=compose(n,x)
        d=jac(u,x,True if kind=='A' else weight_graph)
        if kind=='A':
            gg=torch.cat([jac(d[:,i],x,weight_graph)[:,i:i+1] for i in range(3)],1)
        else:
            gg=torch.cat([jac(p[:,i],x,weight_graph)[:,i:i+1] for i in range(3)],1)
    else:
        h=torch.eye(4,device=device)*FD_H
        offsets=[x]+[x+sig*e for e in h for sig in (1,-1)]
        ur,pr=compose(n,torch.cat(offsets))
        us,ps=ur.chunk(9),pr.chunk(9); u,p=us[0],ps[0]
        d=torch.cat([(us[1+2*i]-us[2+2*i])/(2*FD_H) for i in range(4)],1)
        gg=torch.cat([(ps[1+2*i][:,i:i+1]-ps[2+2*i][:,i:i+1])/(2*FD_H) for i in range(3)],1)
    res=d[:,3:4]-A*gg.sum(1,keepdim=True)-Q
    return torch.cat((p-d[:,:3],res),1) if kind!='A' else res, torch.cat((d,gg),1)
def model(kind,seed):
    torch.manual_seed(seed)
    n=MatchedNet(11,out_dim=4,width=width,depth=depth)
    alpha=torch.get_rng_state()
    if kind=='A':
        one=torch.nn.Linear(width,1)
        with torch.no_grad():
            one.weight.copy_(n.lin[-1].weight[:1]);one.bias.copy_(n.lin[-1].bias[:1])
        n.lin[-1]=one;torch.set_rng_state(alpha)
    return n.to(device)
def sample(rng,n,early=False):
    x=rng.random((n,4))
    if early: x[:n//2,3]**=2
    return torch.tensor(x,device=device)
def sync():
    if device.type=='cuda':torch.cuda.synchronize(device)
def oom(e):
    return isinstance(e,torch.cuda.OutOfMemoryError) or 'out of memory' in str(e).lower()
def mem():
    if device.type=='cuda':
        a=torch.cuda.memory_allocated(device);r=torch.cuda.memory_reserved(device)
        return a,r
    return None,None
def measure(fn):
    sync(); a,r=mem()
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    start=time.perf_counter(); fn();sync();dt=1e3*(time.perf_counter()-start)
    pa=torch.cuda.max_memory_allocated(device) if a is not None else None
    pr=torch.cuda.max_memory_reserved(device) if r is not None else None
    return dict(ms=dt,initial_alloc_MiB=None if a is None else a/2**20,initial_reserved_MiB=None if r is None else r/2**20,peak_alloc_MiB=None if a is None else pa/2**20,peak_reserved_MiB=None if r is None else pr/2**20,delta_alloc_MiB=None if a is None else (pa-a)/2**20,delta_reserved_MiB=None if r is None else (pr-r)/2**20)
args.out.mkdir(parents=True,exist_ok=True)
def sysram():
    if hasattr(os,'sysconf'):
        return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
    if sys.platform=='win32':
        class Status(ctypes.Structure):
            _fields_=[('size',ctypes.c_uint32),('load',ctypes.c_uint32)]+[(str(k),ctypes.c_uint64) for k in ('total','available','page_total','page_available','virtual_total','virtual_available','extended_available')]
        stat=Status();stat.size=ctypes.sizeof(stat)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):return stat.total
    return None
def dump(name,obj): (args.out/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
if args.control:
    n=model('B',42)
    interior=sample(np.random.default_rng(404),64)
    edge=interior.detach().clone()
    for j in range(4): edge[j::4,j]=FD_H/10
    data=[]
    for tag,x in [('interior',interior),('near_boundary',edge)]:
        rb,db=differential(n,x,'B',False);rc,dc=differential(n,x,'C',False)
        for name,b,c in [('derivative',db,dc),('residual',rb,rc)]:
            z=(b-c).detach(); val=z.abs().max().item()
            data.append(dict(region=tag,kind=name,max_abs=val,rms=z.square().mean().sqrt().item(),rel_l2=z.norm().item()/max(b.norm().item(),1e-30),component_max_abs=z.abs().amax(0).tolist(),n=len(x)))
    a=model('A',42)
    assert all(torch.equal(p,q) for l,k in zip(a.lin[:-1],n.lin[:-1]) for p,q in zip(l.parameters(),k.parameters()))
    assert torch.equal(a.w,n.w) and torch.equal(a.lin[-1].weight,n.lin[-1].weight[:1])
    dump('AD_FD_control.json',dict(rows=data,h=FD_H,smoke=args.smoke,source_sha256=hashlib.sha256(source).hexdigest(),threshold_abs=2e-6))
    assert max(row['max_abs'] for row in data)<2e-6
    sys.exit(0)

kind,seed=args.worker,args.seed
n=model(kind,seed); steps=3 if args.smoke else 300; count=12 if args.smoke else 2500
def loss(net,x,graph=True): return differential(net,x,kind,graph)[0].square().mean(0).sum()
raw=[]; summary=[]
meta=dict(variant=kind,seed=seed,parameters=sum(p.numel() for p in n.parameters()),active_parameters=sum(p.numel() for p in n.parameters())-25,smoke=args.smoke)
dump('environment.json',dict(**meta,python=sys.version,platform=platform.platform(),cpu=platform.processor(),host_ram_bytes=sysram(),torch=str(torch.__version__),cuda=torch.version.cuda,device=str(device),gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,vram_bytes=torch.cuda.get_device_properties(device).total_memory if device.type=='cuda' else None,dtype='float64',source_sha256=hashlib.sha256(source).hexdigest(),fd_h=FD_H,deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),steps=steps,optimizer='Adam and cosine',train_sample_seed=seed,eval_sample_seed=777,optimizer_lr=.0016,cube_features=feat.cpu().tolist()))
def append(phase,N,status='OK',**kwargs): summary.append(dict(**meta,phase=phase,n=N,status=status,**kwargs))
def profile(phase,N,warm,fn):
    try:
        for _ in range(warm): fn()
        for i in range(2 if args.smoke else 30):
            row=measure(fn);raw.append(dict(**meta,phase=phase,n=N,rep=i,status='OK',**row))
        samples=[r for r in raw if r['phase']==phase and r['n']==N]
        med=float(np.median([r['ms'] for r in samples])); q=np.percentile([r['ms'] for r in samples],[25,75])
        peak={k:max(r[k] for r in samples) for k in samples[0] if k.endswith('_MiB') and samples[0][k] is not None}
        append(phase,N,median_ms=med,iqr_ms=float(q[1]-q[0]),points_s=N*1000/med if phase.startswith('infer') else None,**peak)
    except (RuntimeError,MemoryError) as e:
        if not oom(e):raise
        append(phase,N,'OOM',error=str(e))
        raw.append(dict(**meta,phase=phase,n=N,rep=-1,status='OOM',error=str(e)))
    if device.type=='cuda': torch.cuda.empty_cache()
try:
    NB=[8,12] if args.smoke else [384,2500]+([8000] if args.extra_8000 else [])
    opt=torch.optim.Adam(n.parameters(),lr=.0016); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps)
    warmnet=model(kind,seed); warmopt=torch.optim.Adam(warmnet.parameters(),lr=.0016)
    wx=sample(np.random.default_rng(811),min(count,384),True)
    def warmstep():
        warmopt.zero_grad(set_to_none=True); loss(warmnet,wx).backward();warmopt.step()
    warmstep();del warmnet,warmopt,wx
    prng=np.random.default_rng(seed)
    ts=time.perf_counter()
    colloc=[sample(prng,count,True) for _ in range((steps+249)//250)]
    sync();append('prepare_collocation',count,median_ms=1e3*(time.perf_counter()-ts))
    ts=time.perf_counter()
    ev=sample(np.random.default_rng(777),32 if args.smoke else 15000); ref=cube_exact(ev.cpu().numpy())
    sync(); append('prepare_evaluation',len(ev),median_ms=1e3*(time.perf_counter()-ts))
    def arrhash(a):
        return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    dump('sample_hashes.json',dict(collocation_sha256=[arrhash(a.cpu().numpy()) for a in colloc], test_points_sha256=arrhash(ev.cpu().numpy()),test_reference_sha256=arrhash(ref),train_rng='numpy default_rng', eval_rng='numpy default_rng'))
    def train():
        for i in range(steps):
            opt.zero_grad(set_to_none=True);loss(n,colloc[i//250]).backward();opt.step();sch.step()
    try:
        training=measure(train);append('training_Adam',count,steps=steps,**training)
        errs={}
        def evaluate():
            with torch.inference_mode(): pred=compose(n,ev)[0].cpu().numpy().ravel()
            rr=np.asarray(ref).ravel();errs['rel_l2_pct']=float(100*np.linalg.norm(pred-rr)/np.linalg.norm(rr))
        eb=measure(evaluate);append('accuracy',len(ev),**errs,**eb)
        torch.save(n.state_dict(),args.out/'model.pt')
        del opt,sch
        n.zero_grad(set_to_none=True)
    except RuntimeError as e:
        if not oom(e):raise
        append('training_Adam_or_evaluation',count,'OOM',error=str(e))
    for N in NB:
        x=sample(np.random.default_rng(111+N),N,True)
        for phase in ('residual','residual_backward','adam_step'):
            # One independent same-seed replica per measurement condition; never warms trained results.
            z=model(kind,seed); o=torch.optim.Adam(z.parameters(),lr=.0016)
            def run():
                o.zero_grad(set_to_none=True)
                if phase=='residual': differential(z,x,kind,False)
                else:
                    loss(z,x).backward()
                    if phase=='adam_step':o.step()
            profile(phase,N,1 if args.smoke else 10,run)
            del o,z
    for N in ([1,16] if args.smoke else [1,1024,15000]):
        x=sample(np.random.default_rng(910+N),N)
        inp=features(x)
        @torch.inference_mode()
        def fw(): n(inp)
        @torch.inference_mode()
        def complete(): compose(n,x)[0]
        profile('infer_forward',N,1 if args.smoke else 10,fw)
        profile('infer_complete_device',N,1 if args.smoke else 10,complete)
finally:
    dump('summary.json',summary); dump('raw.json',raw)


