"""Recompute descriptive summaries from retained records; no scientific imports."""
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev
ROOT = Path(__file__).resolve().parent
SEEDS = (42, 137, 2026)

def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))

def stats(values):
    return dict(n=len(values), mean=mean(values), sample_sd=stdev(values))

def main():
    report = {"scope": "Arithmetic from recorded data, not new training, inference or timing."}
    a = {r["domain"]:r for r in rows("full_budget/A_errors.csv")}
    groups = {
        "familiar7": ["cube","cyl_R.50_H1","cyl_R.40_H1","cyl_R.30_H1","sphere_R.50","sphere_R.42","sphere_R.35"],
        "radius5": ["sphere_R.30","sphere_R.25","sphere_R.22","cyl_R.25_H1","cyl_R.20_H1"],
    }
    groups["transfer6"] = groups["radius5"] + ["cyl_R.50_H.70"]
    budget={}
    for name,group in groups.items():
        by_seed={seed:mean(float(a[d][f"seed_{seed}_percent"]) for d in group) for seed in SEEDS}
        budget[name]={"original_percent":mean(float(a[d]["original_checkpoint_percent"]) for d in group),
                      "by_seed_percent":by_seed, **stats(list(by_seed.values()))}
    budget["original_reduced_height_percent"]=float(a["cyl_R.50_H.70"]["original_checkpoint_percent"])
    report["full_budget"]=budget
    four=read_json("representation/four_arm/primary/runs.json")
    e1d=read_json("representation/e1d/primary/runs.json")
    assert len(four)==12 and len(e1d)==3
    variants=sorted({r["variant"] for r in four+e1d})
    for seed in SEEDS:
        runs=[r for r in four+e1d if r["seed"]==seed]
        assert len(runs)==5 and len({r["variant"] for r in runs})==5
        assert all(r["initial_sha256"]==runs[0]["initial_sha256"] and r["batch_sha256"]==runs[0]["batch_sha256"] for r in runs)
    report["representation"]={
        v:{group+"_percent":stats([100*mean(r[group]["domains"].values()) for r in four+e1d if r["variant"]==v]) for group in ("test","transfer")} for v in variants}
    report["paired_fingerprints_match"]=True
    g=rows("gpu_benchmark/gpu_results/B_benchmark.csv")
    profiles={}
    for n in (384,2500,8000):
        profiles[str(n)]={}
        for variant in "ABC":
            group=[r for r in g if r["phase"]=="adam_step" and int(r["n"])==n and r["variant"]==variant]
            assert {int(r["seed"]) for r in group}==set(SEEDS)
            success=[r for r in group if r["status"]=="OK"]
            profiles[str(n)][variant]={"successful_seeds":len(success),"failed_seeds":3-len(success)}
            if len(success)==3:
                profiles[str(n)][variant].update({k:median(float(r[k]) for r in success) for k in ("median_ms","peak_alloc_MiB","peak_reserved_MiB")})
    p=profiles["2500"]
    report["gpu_adam_step"]={"profiles":profiles,
        "fd_time_reduction_percent_2500":100*(1-p["C"]["median_ms"]/p["B"]["median_ms"]),
        "fd_allocated_increase_percent_2500":100*(p["C"]["peak_alloc_MiB"]/p["B"]["peak_alloc_MiB"]-1),
        "fd_time_increase_percent_8000":100*(profiles["8000"]["C"]["median_ms"]/profiles["8000"]["B"]["median_ms"]-1)}
    cpu=rows("numerical_checks/cost_raw.csv")
    cpu_summary={}
    for method in sorted({r["method"] for r in cpu}):
        rr=[r for r in cpu if r["method"]==method and int(r["block"])>=0]
        assert {int(r["block"]) for r in rr}==set(range(15))
        cpu_summary[method]={k:median(float(r[k]) for r in rr) for k in ("wall_ms","cpu_ms","rel_pct")}
    report["cpu_timing"]={"methods":cpu_summary,"PINN_over_FD50_wall_ratio":cpu_summary["PINN"]["wall_ms"]/cpu_summary["50"]["wall_ms"]}
    prism={}
    for line in (ROOT/"numerical_checks/prism.log").read_text().splitlines():
        if line.startswith("A/"):
            items=line.split();prism[items[0]]=float(items[1])
    assert len(prism)==4
    report["prism_percent"]={"original":prism["A/original/e4_unified_spectral_gwn.pt"], "repeats":stats([v for k,v in prism.items() if "/seed_" in k])}
    sensitivity={int(t[0]):float(t[1]) for line in (ROOT/"numerical_checks/sensitivity.log").read_text().splitlines() if (t:=line.split())}
    assert set(sensitivity)=={-4,-2,-1,0,1,2,4}
    report["eigenvalue_perturbation_mean_error_percent"]={str(n):[min(sensitivity[n],sensitivity[-n]),max(sensitivity[n],sensitivity[-n])] for n in (1,2,4)}
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__ == "__main__":
    main()
