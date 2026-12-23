import argparse
import hashlib
import itertools
import json
import math
import os
import time
from pathlib import Path
from zipfile import ZipFile

from e1d_proposed import fields_full_scaled, physical_fields, residual_full_scaled, physical_residual_from_scaled

MODES = ("fully_scaled",)
SEEDS = (42, 137, 2026)
SOURCE = "experiments/train_family_pinn.py"
SOURCE_SHA = "462189d3fc4ed9afc2e04bf4a870c735977ea1a3a3e491440a37663127646383"
CUDA_UUID = os.environ.get("CUDA_VISIBLE_DEVICES")
GPU_NAME = "NVIDIA GeForce RTX 3070"
CUT = "# отложенные точки для выбора лучшего состояния при L-BFGS"
p = argparse.ArgumentParser()
p.add_argument("source", type=Path, help="Original train_family_pinn.py")
p.add_argument("output", type=Path)
p.add_argument("--smoke", action="store_true")
p.add_argument("--cpu-smoke", action="store_true")
p.add_argument("--r2-primary", type=Path, required=True)
args = p.parse_args()
if args.cpu_smoke:
    assert args.smoke
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

root = args.output.resolve()
root.mkdir(parents=True, exist_ok=True)
started = time.monotonic()
stage = "SMOKE" if args.smoke else "PRIMARY"
results = root / ("smoke" if args.smoke else "primary")
results.mkdir(exist_ok=False)

def dump(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)

def status(phase, **details):
    dump(root / "STATUS.json", dict(status=phase, pid=os.getpid(), phase=stage,
                                  output=str(root), elapsed_s=time.monotonic()-started, **details))

def tensor_hash(t):
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()

def load_source():
    data = args.source.read_bytes()
    assert hashlib.sha256(data).hexdigest() == SOURCE_SHA
    source, marker, _ = data.decode("utf-8").partition(CUT)
    assert marker
    os.environ["K1_OUT"] = str(results / "scratch")
    os.environ.pop("K1_SMOKE", None)
    ns = {"__file__": str(results / "archive_source.py"), "__name__": "r2_archive"}
    exec(compile(source, SOURCE, "exec"), ns)
    return ns

status("RUNNING", step="initialization")
torch.set_num_threads(1)
if not args.cpu_smoke and not CUDA_UUID:
    raise RuntimeError("R2 requires the one explicitly selected RTX 3070 CUDA device")
if not args.cpu_smoke and (not torch.cuda.is_available() or torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != GPU_NAME):
    raise RuntimeError("R2 requires exactly one visible CUDA device named NVIDIA GeForce RTX 3070")
torch.backends.cudnn.benchmark = False
ns = load_source()
A, Q, device, Net = (ns[k] for k in ("A", "Q", "device", "Net"))
domains = ns["TRAIN"]
transfer = ns["TRANSFER"][:-1]  # Historical radius-transfer geometries; exclude the flawed height mask.
h = 1e-4
ncoll, adam_n, lb_chunks, lb_n, resample = (384, 3, 1, 2, 2) if args.smoke else (384, 300, 4, 25, 75)
seeds = SEEDS[:1] if args.smoke else SEEDS
config = dict(stage=stage, domains=[g.name for g in domains], transfer=[g.name for g in transfer],
              seeds=seeds, variants=MODES, ncoll=ncoll, adam=adam_n, lbfgs_chunks=lb_chunks,
              lbfgs_max_iter_per_chunk=lb_n, resample=resample, fd_h=h, source_sha256=SOURCE_SHA,
              device="CPU_SMOKE" if args.cpu_smoke else torch.cuda.get_device_name(0), pytorch=torch.__version__, cuda=torch.version.cuda,
              dtype="float64", threads=torch.get_num_threads(), nvalid=128 if args.smoke else 4000,
              ntest=256 if args.smoke else 15000, ntransfer=256 if args.smoke else 8000)
dump(results / "protocol_actual.json", config)
tt = ns["tt"]
eye = torch.eye(4, device=device)

def chart(g, mode):
    if mode not in ("coordinates","fully_scaled"):
        return tt((1., 1., 1., 1.)), tt((0., 0., 0., 0.))
    length = math.sqrt(g.lam1)
    center = (0.5, 0.5, 0.5, 0) if g.name.startswith("шар") else (0.5, 0.5, 0., 0)
    if g is domains[0]:
        center = (0., 0., 0., 0.)
    return tt((length, length, length, A*g.lam1)), tt(center)

def fields(net, Y, g, mode, scale, origin):
    X = Y / scale + origin
    w = g.w(X)
    gw = g.w_grad(X) / math.sqrt(g.lam1)
    raw = net(torch.cat((Y, w, gw, g.gfeat.expand(len(X), -1)), dim=1))
    t = X[:, 3:4]
    if mode == "spectral":
        envelope = -torch.expm1(-A*g.lam1*t)
    else:
        envelope = t
    amplitude = 1.0 if mode == "plain" else Q/(A*g.lam1)
    return amplitude * envelope * w * raw[:, :1], raw[:, 1:]

def predict(net, X, g, mode):
    scale, origin = chart(g, mode)
    if mode == "fully_scaled":
        theta,P = fields_full_scaled(net,(X-origin)*scale,g,scale,origin,A,Q)
        return physical_fields(theta,P,g.lam1,A,Q)
    return fields(net, (X-origin)*scale, g, mode, scale, origin)

def residual(net, X, g, mode, step=h):
    scale, origin = chart(g, mode)
    if mode == "fully_scaled":
        return residual_full_scaled(net,X,g,scale,origin,step)
    Y = (X-origin)*scale
    shifts = (eye*scale)*step
    samples = torch.cat([Y] + [Y + sign*d for d in shifts for sign in (1, -1)])
    u, flux = fields(net, samples, g, mode, scale, origin)
    u = u.reshape(9, len(X), 1)
    flux = flux.reshape(9, len(X), 3)
    chain = scale / (2 * scale * step)
    d_u = torch.column_stack([(u[2*d+1]-u[2*d+2])*chain[d] for d in range(4)])
    div = sum((flux[2*d+1, :, d]-flux[2*d+2, :, d])*chain[d] for d in range(3))
    return torch.column_stack((flux[0]-d_u[:, :3], d_u[:, 3]-A*div-Q))

def cloud(g, n, rng, early):
    parts, count = [], 0
    while count < n:
        c = rng.random((max(64, int(n*2.5)), 3))
        c = c[g.inside(c)]
        parts.append(c)
        count += len(c)
    c = np.concatenate(parts)[:n]
    t = rng.random(n)
    if early:
        t[:n//2] **= 2
    return np.column_stack((c, t))

def eval_data(geoms, n, seed):
    rng = np.random.default_rng(seed)
    samples = []
    for g in geoms:
        x = cloud(g, n, rng, False)
        ref = np.concatenate([g.exact(v).ravel() for v in np.array_split(x, math.ceil(n/256))])
        samples.append((g, tt(x), ref))
    return samples

valid = eval_data(domains, config["nvalid"], 321009)
test = eval_data(domains, config["ntest"], 777077)
outside = eval_data(transfer, config["ntransfer"], 777078)
dump(results / "evaluation_samples.json", {
    split: [{"domain": g.name, "n": len(X), "points_sha256": tensor_hash(X),
             "reference_sha256": hashlib.sha256(ref.tobytes()).hexdigest()} for g, X, ref in data]
    for split, data in (("validation", valid), ("test", test), ("transfer", outside))
})

@torch.no_grad()
def evaluate(net, data, mode):
    rows = {}
    for g, x, ref in data:
        u = torch.cat([predict(net, xc, g, mode)[0] for xc in x.split(2048)]).cpu().numpy().ravel()
        rows[g.name] = float(np.linalg.norm(u-ref)/np.linalg.norm(ref))
    return dict(domains=rows, mean=float(np.mean(list(rows.values()))))

def sampled(rng):
    return [tt(cloud(g, ncoll, rng, True)) for g in domains]

def backward(net, batches, mode):
    losses = []
    for g, X in zip(domains, batches):
        r = residual(net, X, g, mode)
        loss = r.square().mean(dim=0).sum()
        loss.backward()
        losses.append(loss.detach())
    return torch.stack(losses).sum()

def diagnostics(net, mode, path):
    g = domains[-1]
    condition_errors = {}
    for geom, point in ((domains[0], (0.,.5,.5)), (domains[1], (1.,.5,.5)), (g, (.85,.5,.5))):
        X = tt([[.5,.5,.5,0.], [*point,.4]])
        with torch.no_grad():
            u, _ = predict(net, X, geom, mode)
        condition_errors[geom.name] = float(u.abs().max())
    assert max(condition_errors.values()) < 1e-14
    # Independently form the finite differences in original coordinates.
    x = tt(cloud(g, 16, np.random.default_rng(100), False))
    with torch.no_grad():
        _, flux = predict(net, x, g, mode)
        ds, div = [], 0
        for j, shift in enumerate(eye*h):
            ul, pl = predict(net, x+shift, g, mode)
            ur, pr = predict(net, x-shift, g, mode)
            ds.append((ul-ur)/(2*h))
            if j < 3:
                div += (pl[:,j]-pr[:,j])/(2*h)
        target = torch.column_stack((flux-torch.column_stack(ds[:3]), ds[3].ravel()-A*div-Q))
        δ = float((physical_residual_from_scaled(residual(net,x,g,mode),g.lam1,A,Q)-target).abs().max())
        assert δ < 1e-9
    dump(path, {"max_BC_IC_absolute_by_domain": condition_errors, "physical_stencil_difference_max": δ,
                "coordinate_channel_scale": chart(g, mode)[0].tolist()})

def save(path, **state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)

rp={}
if not args.smoke:
    prev=json.loads((args.r2_primary/"runs.json").read_text(encoding="utf8"))
    assert len(prev)==12
    for se in seeds:
        group=[x for x in prev if x["seed"]==se]
        assert {x["variant"] for x in group}=={"plain","amplitude","spectral","coordinates"}
        assert all(x["initial_sha256"]==group[0]["initial_sha256"] and x["batch_sha256"]==group[0]["batch_sha256"] for x in group)
        rp[se]=group[0]
    hist=json.loads((args.r2_primary/"evaluation_samples.json").read_text(encoding="utf8"))
    actual=json.loads((results/"evaluation_samples.json").read_text(encoding="utf8"))
    assert actual==hist, "Historical validation/test/transfer fingerprint differs; no paired claim"
all_rows = []
for seed, mode in itertools.product(seeds, MODES):
    run = results / f"{seed}_{mode}"
    run.mkdir()
    rng = np.random.default_rng(seed)
    if not args.cpu_smoke: torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    net = Net(ns["IN_DIM"], width=128, depth=5).to(device)
    initial = hashlib.sha256("".join(tensor_hash(v) for v in net.state_dict().values()).encode()).hexdigest()
    diagnostics(net, mode, run / "equivalence_checks.json")
    if not args.smoke:
        assert initial == rp[seed]["initial_sha256"], f"Initial tensor mismatch: {seed}"
        audit_rng = np.random.default_rng(seed)
        planned = [[tensor_hash(x) for x in sampled(audit_rng)] for _ in range((adam_n-1)//resample+2)]
        assert planned == rp[seed]["batch_sha256"], f"Collocation mismatch: {seed}"
    adam = torch.optim.Adam(net.parameters(), lr=.0016)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(adam, T_max=adam_n)
    history, digests, t0 = [], [], time.monotonic()
    for i in range(adam_n):
        if i % resample == 0:
            batches = sampled(rng)
            digests.append([tensor_hash(x) for x in batches])
        adam.zero_grad(set_to_none=True)
        loss = backward(net, batches, mode)
        adam.step()
        sched.step()
        if (i+1) % resample == 0 or i+1 == adam_n:
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Non-finite loss at {seed} {mode} Adam step {i+1}")
            status("RUNNING", seed=seed, variant=mode, optimizer="Adam", iteration=i+1, total=adam_n, completed_runs=len(all_rows))
            save(run/"adam_latest.pt", model=net.state_dict(), optimizer=adam.state_dict(), scheduler=sched.state_dict(),
                 rng=rng.bit_generator.state, iteration=i+1, variant=mode, seed=seed)
    adam_elapsed = time.monotonic()-t0
    batches = sampled(rng)
    digests.append([tensor_hash(x) for x in batches])
    lb = torch.optim.LBFGS(net.parameters(), max_iter=lb_n, history_size=100, line_search_fn="strong_wolfe",
                           tolerance_grad=1e-16, tolerance_change=1e-16)
    best = math.inf
    lb_start = time.monotonic()
    calls = 0
    def closure():
        global calls
        calls += 1
        lb.zero_grad(set_to_none=True)
        return backward(net, batches, mode)
    for i in range(lb_chunks):
        status("RUNNING", seed=seed, variant=mode, optimizer="LBFGS", chunk=i+1, total=lb_chunks, completed_runs=len(all_rows))
        lb.step(closure)
        val = evaluate(net, valid, mode)["mean"]
        it = int(lb.state[next(net.parameters())]["n_iter"])
        history.append(dict(chunk=i+1, validation_l2=val, cumulative_iterations=it, cumulative_closures=calls))
        if val < best-1e-4:
            best = val
            save(run/"selected.pt", model=net.state_dict(), selected_chunk=i+1, validation_l2=val, seed=seed, variant=mode)
        save(run/"lbfgs_latest.pt", model=net.state_dict(), optimizer=lb.state_dict(), chunk=i+1, seed=seed, variant=mode)
        dump(run/"progress.json", history)
    lb_elapsed = time.monotonic()-lb_start
    picked = torch.load(run/"selected.pt", map_location=device, weights_only=True)
    net.load_state_dict(picked["model"])
    row = dict(seed=seed, variant=mode, initial_sha256=initial, batch_sha256=digests,
               selected_chunk=picked["selected_chunk"], validation_l2=best,
               test=evaluate(net, test, mode), transfer=evaluate(net,outside,mode),
               adam_updates=adam_n, lbfgs=history, adam_seconds=adam_elapsed, lbfgs_seconds=lb_elapsed,
               peak_cuda_allocated=0 if args.cpu_smoke else int(torch.cuda.max_memory_allocated()),
               normalized_loss=True)
    if not args.smoke:
        assert digests==rp[seed]["batch_sha256"]
    dump(run/"metrics.json", row)
    all_rows.append(row)
    dump(results/"runs.json", all_rows)
    print(seed, mode, row["test"]["mean"], flush=True)
for seed in seeds:
    pair = [r for r in all_rows if r["seed"] == seed]
    assert len({r["initial_sha256"] for r in pair}) == 1
    assert all(r["batch_sha256"] == pair[0]["batch_sha256"] for r in pair)
status("SMOKE_COMPLETE" if args.smoke else "NUMERICAL_COMPLETE", completed_runs=len(all_rows))

