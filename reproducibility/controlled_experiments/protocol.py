"""Frozen experimental design and pure-Python verification utilities."""
from pathlib import Path
import csv, hashlib, json, math, statistics

SEEDS = (42, 137, 2026)
FULL_SEED = 42
DOMAINS = ('cube','cyl_R.50_H1','cyl_R.40_H1','cyl_R.30_H1','sphere_R.50','sphere_R.42','sphere_R.35','sphere_R.30','sphere_R.25','sphere_R.22','cyl_R.25_H1','cyl_R.20_H1','cyl_R.50_H.70')
COMPONENTS = ('compat_x','compat_y','compat_z','heat_equation')
# descriptor inputs, basis count, trainable logits, gradient normalization.
ARMS = {
    'D0_A9': (False,9,True,True),
    'D1_A9': (True,9,True,True),
    'D0_A4': (False,4,True,True),
    'D1_A4': (True,4,True,True),
    'D1_F4': (True,4,False,True),
    'D1_A4_rawgrad': (True,4,True,False),
}
CONTRASTS = (
    ('descriptors_at_A9','D1_A9','D0_A9'),
    ('descriptors_at_A4','D1_A4','D0_A4'),
    ('four_vs_nine_D0','D0_A4','D0_A9'),
    ('four_vs_nine_D1','D1_A4','D1_A9'),
    ('adaptive_vs_fixed_four','D1_A4','D1_F4'),
    ('normalized_vs_raw_gradient','D1_A4','D1_A4_rawgrad'),
)
FULL = dict(ncoll=2500,adam=2000,resample=250,blocks=30,lbfgs=300,patience=6)
REDUCED = dict(ncoll=384,adam=300,resample=75,blocks=4,lbfgs=25,patience=None)
SMOKE = dict(ncoll=32,adam=3,resample=2,blocks=1,lbfgs=2,patience=None)
SOURCE_HASHES = {
 'train_family_pinn.py':'462189d3fc4ed9afc2e04bf4a870c735977ea1a3a3e491440a37663127646383',
 'e4_unified_spectral_gwn.pt':'0f084e9a2103f23be55c650ea908dcb34960236f3575c3e25ee6f5c5fea54553',
 'A_evaluation_points.npz':'d47d20d2fdb8bf91d1d3150a0ed38a84d8447474f7933f939e3ddd1030ed1f0e',
 'archived_baseline.json':'158104d4789b860c446bb5e9e6867927eea67f01f216df1909e32122cd3ec873',
}
def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def verified_sources(root):
    for name,expected in SOURCE_HASHES.items():
        if sha(root/name)!=expected: raise ValueError(f'Source hash mismatch: {name}')
def dump(path, obj):
    path=Path(path); tmp=path.with_name(path.name+'.part')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)
def append(path,obj):
    with Path(path).open('a',encoding='utf-8') as f:
        f.write(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
def rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]
def write_csv(path, records):
    if not records: raise ValueError('Empty CSV')
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
def check_components(row):
    c=row['components_by_domain']; s=row['component_sums']
    if len(c)!=7 or any(len(r)!=4 for r in c) or len(s)!=4:
        raise ValueError('Expected 7 x 4 residual MSEs')
    if not all(math.isfinite(x) and x>=0 for r in c for x in r):
        raise ValueError('Invalid MSE')
    for j in range(4):
        if not math.isclose(sum(r[j] for r in c),s[j],rel_tol=1e-12,abs_tol=1e-14):
            raise ValueError('Component sum mismatch')
    if not math.isclose(sum(s),row['objective'],rel_tol=1e-12,abs_tol=1e-14):
        raise ValueError('Total loss mismatch')
def check_errors(result):
    e=result['errors_percent']
    v=[e[k] for k in DOMAINS]
    if not all(math.isfinite(x) and x>=0 for x in v): raise ValueError('Invalid test error')
    for k,x in [('mean_train7',v[:7]),('mean_radius_transfer5',v[7:12]),('mean_transfer6',v[7:])]:
        if not math.isclose(e[k],statistics.mean(x),rel_tol=1e-12,abs_tol=1e-12):
            raise ValueError(f'Group mean mismatch {k}')
def paired_summary(results):
    """Signed contrasts (first minus second); errors in percentage points."""
    idx={(r['seed'],r['arm']):r for r in results}
    if set(idx)!={(s,a) for s in SEEDS for a in ARMS} or len(results)!=len(idx):
        raise ValueError('Incomplete/duplicate ablation runs')
    for seed in SEEDS:
        r=[idx[seed,a] for a in ARMS]
        for k in ('common_linear_init_sha256','batch_sha256','evaluation_sha256'):
            if any(x[k]!=r[0][k] for x in r): raise ValueError(f'Pairing failure {seed} {k}')
    groups=('mean_train7','mean_radius_transfer5','cyl_R.50_H.70')
    individual=[]; summary=[]; contrasts=[]
    for arm in ARMS:
        for seed in SEEDS:
            r=idx[seed,arm];check_errors(r)
            individual.append(dict(seed=seed,arm=arm,**r['errors_percent']))
        for g in groups:
            vv=[idx[s,arm]['errors_percent'][g] for s in SEEDS]
            summary.append(dict(arm=arm,metric=g,mean_percent=statistics.mean(vv),sample_sd_pp=statistics.stdev(vv),n=3))
    for label,a,b in CONTRASTS:
        for g in groups:
            vv=[idx[s,a]['errors_percent'][g]-idx[s,b]['errors_percent'][g] for s in SEEDS]
            contrasts.append(dict(contrast=label,first=a,second=b,metric=g,seed42_pp=vv[0],seed137_pp=vv[1],seed2026_pp=vv[2],mean_difference_pp=statistics.mean(vv),sample_sd_pp=statistics.stdev(vv)))
    for g in groups:
        vv=[(idx[s,'D1_A4']['errors_percent'][g]-idx[s,'D0_A4']['errors_percent'][g])-(idx[s,'D1_A9']['errors_percent'][g]-idx[s,'D0_A9']['errors_percent'][g]) for s in SEEDS]
        contrasts.append(dict(contrast='descriptor_basis_interaction',first='D1_A4-D0_A4',second='D1_A9-D0_A9',metric=g,seed42_pp=vv[0],seed137_pp=vv[1],seed2026_pp=vv[2],mean_difference_pp=statistics.mean(vv),sample_sd_pp=statistics.stdev(vv)))
    return individual,summary,contrasts
