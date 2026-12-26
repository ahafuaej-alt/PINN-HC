"""Read-only validation of execution outputs; no PyTorch required."""
import argparse, csv, io, json, math, hashlib, statistics, tempfile, zipfile
from pathlib import Path, PurePosixPath
from protocol import *

def readj(p): return json.loads(p.read_text(encoding='utf-8'))
def read_manifest(root):
    p=root/'RESULT_MANIFEST.tsv'
    with p.open(encoding='utf-8',newline='') as f: r=list(csv.DictReader(f,delimiter='\t'))
    seen=set()
    for x in r:
        name=x['path']; q=PurePosixPath(name)
        if q.is_absolute() or '..' in q.parts or name in seen: raise ValueError(f'Unsafe/duplicate path: {name}')
        seen.add(name); v=root/name
        if not v.is_file() or v.stat().st_size!=int(x['bytes']) or sha(v)!=x['sha256']:
            raise ValueError(f'Bad manifest entry: {name}')
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p.name!='RESULT_MANIFEST.tsv'}
    if seen!=actual: raise ValueError('Manifest membership mismatch')
    return len(r)
def close(a,b):
    if not math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-14):raise ValueError(f'Numeric mismatch {a} != {b}')
def check_batch_archive(path,digests,n):
    import struct, ast
    with zipfile.ZipFile(path) as z:
        want={f'b{i:02d}_d{j:02d}.npy' for i in range(len(digests)) for j in range(7)}
        if set(z.namelist())!=want:raise ValueError('Batch archive membership mismatch')
        for i,b in enumerate(digests):
            for j,h in enumerate(b):
                f=z.read(f'b{i:02d}_d{j:02d}.npy')
                if f[:6]!=b'\x93NUMPY':raise ValueError('Not NPY')
                version=f[6];size=2 if version==1 else 4
                length=int.from_bytes(f[8:8+size],'little')
                header=ast.literal_eval(f[8+size:8+size+length].decode('latin1').strip())
                raw=f[8+size+length:]
                if header['shape']!=(n,4) or header['fortran_order'] or header['descr'] not in ('<f8','=f8') or len(raw)!=n*4*8:
                    raise ValueError('Invalid batch shape/dtype')
                if hashlib.sha256(raw).hexdigest()!=h:raise ValueError('Collocation batch digest mismatch')
def check_run(folder,smoke,full):
    r=readj(folder/'result.json'); check_errors(r)
    if r['smoke']!=smoke:raise ValueError('Smoke status mismatch')
    cfg=SMOKE if smoke else FULL if full else REDUCED
    if r['config']!=cfg:raise ValueError('Execution budget differs')
    if r['stored_parameters']!=84657 or r['adam_steps']!=cfg['adam']:raise ValueError('Architecture or Adam update mismatch')
    if not full:
        if r['arm'] not in ARMS or r['seed'] not in SEEDS:raise ValueError('Unknown arm/seed')
        expect=84657 if ARMS[r['arm']][2] else 84612
        if r['optimizer_parameters']!=expect:raise ValueError('Optimizer parameter mismatch')
    if full and (r['seed']!=FULL_SEED or r['arm']!='full' or r['optimizer_parameters']!=84657):
        raise ValueError('Full-budget model mismatch')
    if r['evaluation_sha256']!=SOURCE_HASHES['A_evaluation_points.npz']:raise ValueError('Evaluation identity mismatch')
    if len(r['batch_sha256'])!=math.ceil(cfg['adam']/cfg['resample'])+1:raise ValueError('Batch count')
    events=rows(folder/'loss_events.jsonl')
    for e in events:check_components(e)
    pre=[e for e in events if e['event']=='adam_pre_update']
    post=[e for e in events if e['event']=='adam_post_update']
    closures=[e for e in events if e['event']=='lbfgs_closure']
    ends=[e for e in events if e['event']=='lbfgs_block_end']
    if sum(map(len,[pre,post,closures,ends]))!=len(events):raise ValueError('Unexpected event type')
    if [e['completed_updates'] for e in pre]!=list(range(cfg['adam'])):raise ValueError('Adam log incomplete')
    matches=[i for i in range(1,cfg['adam']+1) if i%cfg['resample']==0 or i==cfg['adam']]
    if [e['completed_updates'] for e in post]!=matches:raise ValueError('Missing Adam post-update records')
    if [e['closure_call'] for e in closures]!=list(range(1,r['closure_calls']+1)):raise ValueError('Closure log incomplete')
    if [e['block'] for e in ends]!=list(range(1,r['lbfgs_blocks']+1)):raise ValueError('Missing L-BFGS endpoints')
    if any(e['batch']!=len(r['batch_sha256'])-1 for e in closures+ends):raise ValueError('L-BFGS batch mismatch')
    best=math.inf;bad=0;selected=0;last=0
    for i,e in enumerate(ends,1):
        block=[c for c in closures if c['block']==i]
        if not block or [x['call_in_block'] for x in block]!=list(range(1,len(block)+1)):raise ValueError('Closure block order')
        close(block[0]['objective'],e['loss_start'])
        if e['iterations']<last or e['iterations']-last>cfg['lbfgs']:raise ValueError('Iteration count')
        last=e['iterations']
        v=e['validation_fraction']
        if not math.isfinite(v) or v<0:raise ValueError('Invalid validation')
        improve=v<best-1e-4
        if e['selected']!=improve:raise ValueError('Selection flag')
        if improve:best=v;selected=i;bad=0
        else:bad+=1
        if cfg['patience'] is not None and bad>=cfg['patience'] and i!=len(ends):raise ValueError('Training continued after patience')
    if len(ends)!=cfg['blocks'] and (cfg['patience'] is None or bad<cfg['patience']):raise ValueError('Premature termination')
    if selected!=r['selected_block'] or last!=r['lbfgs_iterations']:raise ValueError('Selection/iteration result mismatch')
    close(best,r['best_validation_fraction'])
    for name in ('initial.pt','best.pt','last.pt'):
        if not (folder/name).is_file() or not zipfile.is_zipfile(folder/name):raise ValueError(f'Missing checkpoint {name}')
    if full:
        for e in post+ends:
            if not (folder/e['checkpoint']).is_file():raise ValueError('Missing endpoint model snapshot')
    return r
def validate(root,manifest=True,expected_status=None):
    root=Path(root)
    status=readj(root/'STATUS.json');mode=status['mode'];smoke=status['smoke']
    actual=expected_status or status['status']
    if manifest: count=read_manifest(root)
    else: count=None
    if actual not in ('NUMERICAL_COMPLETE','SMOKE_COMPLETE'):raise ValueError(f"Run not complete: {actual}")
    if smoke!=(mode=='smoke') or actual!=('SMOKE_COMPLETE' if smoke else 'NUMERICAL_COMPLETE'):raise ValueError('Status inconsistent')
    if not readj(root/'baseline_check.json')['passed'] or not readj(root/'instrumentation_checks.json')['passed']:raise ValueError('Prechecks failed')
    results=[]; planned=[]
    if mode in ('all','ablation','smoke'):
        for seed in ((42,) if smoke else SEEDS):
            seedruns=[]
            for arm in ARMS:
                folder=f'ablation_{seed}_{arm}';planned.append(folder)
                r=check_run(root/folder,smoke,False)
                if (r['seed'],r['arm'])!=(seed,arm):raise ValueError('Run ID mismatch')
                seedruns.append(r);results.append(r)
            if len({r['common_linear_init_sha256'] for r in seedruns})!=1 or any(r['batch_sha256']!=seedruns[0]['batch_sha256'] for r in seedruns):raise ValueError('Pairing failure')
            check_batch_archive(root/f'paired_batches_seed{seed}.npz',seedruns[0]['batch_sha256'],seedruns[0]['config']['ncoll'])
        if not smoke:
            a,b,c=paired_summary(results)
            for name,expected in [('ablation_individual.csv',a),('ablation_summary.csv',b),('ablation_contrasts.csv',c)]:
                with (root/name).open(encoding='utf-8-sig',newline='') as f:
                    q=list(csv.DictReader(f))
                if q!=[{k:str(v) for k,v in r.items()} for r in expected]:raise ValueError(f'CSV mismatch {name}')
    if mode in ('all','full','smoke'):
        planned.append('full_seed42')
        r=check_run(root/'full_seed42',smoke,True)
        check_batch_archive(root/'full_batches.npz',r['batch_sha256'],r['config']['ncoll'])
    if status['completed']!=planned:raise ValueError('Completed-run list differs')
    return {'status':actual,'manifest_entries':count,'runs_verified':len(planned)}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('path',type=Path);a=p.parse_args()
    if a.path.is_dir(): print(json.dumps(validate(a.path),indent=2)); return
    with tempfile.TemporaryDirectory() as t,zipfile.ZipFile(a.path) as z:
        seen=set()
        for x in z.infolist():
            q=PurePosixPath(x.filename)
            if q.is_absolute() or '..' in q.parts or x.filename in seen or '\\' in x.filename or ':' in x.filename:
                raise ValueError('Unsafe ZIP path')
            seen.add(x.filename)
        if z.testzip() is not None:raise ValueError('ZIP CRC error')
        z.extractall(t)
        print(json.dumps(validate(t),indent=2))
if __name__=='__main__':main()
