"""Verify retained files and optional dependency availability without running scientific programs."""
import argparse
import ast
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verified_path(relative):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError(f"Missing or invalid package file: {relative}")
    return path

def verify():
    sources = {}
    with (ROOT / "SOURCE_SHA256.tsv").open(encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream, delimiter="\t"):
            rel = record["path"]
            if rel in sources:
                raise ValueError(f"Duplicate manifest path: {rel}")
            path = verified_path(rel)
            if sha(path) != record["distributed_sha256"]:
                raise ValueError(f"Source hash mismatch: {rel}")
            sources[rel] = record["distributed_sha256"]
    manifest = ROOT / "PACKAGE_SHA256.tsv"
    if manifest.exists():
        with manifest.open(encoding="utf-8", newline="") as stream:
            records = list(csv.DictReader(stream, delimiter="\t"))
        expected = {r["path"] for r in records}
        if len(expected) != len(records):
            raise ValueError("Duplicate package manifest path")
        for record in records:
            if sha(verified_path(record["path"])) != record["sha256"]:
                raise ValueError(f"Package hash mismatch: {record['path']}")
        actual = {
            str(p.relative_to(ROOT).as_posix()) for p in ROOT.rglob("*")
            if p.is_file() and p != manifest and "__pycache__" not in p.parts
        }
        if actual != expected:
            raise ValueError(f"Package file set differs: {sorted(actual ^ expected)}")
    counts = dict(sources=len(sources), python=0, json=0, jsonl=0, checkpoints=0, npz=0)
    for rel in sources:
        p = verified_path(rel)
        if p.suffix == ".py":
            ast.parse(p.read_bytes(), filename=rel)
            counts["python"] += 1
        elif p.suffix == ".json":
            json.loads(p.read_bytes())
            counts["json"] += 1
        elif p.suffix == ".jsonl":
            for line in p.read_text(encoding="utf-8-sig").splitlines():
                json.loads(line)
            counts["jsonl"] += 1
        elif p.suffix in {".pt", ".npz"}:
            # Container CRC only; never deserialize pickle or run a model.
            with zipfile.ZipFile(p) as z:
                bad = z.testzip()
                if bad is not None:
                    raise ValueError(f"Corrupt container: {rel}: {bad}")
            counts["checkpoints" if p.suffix == ".pt" else "npz"] += 1
    print("Verified package:", json.dumps(counts, sort_keys=True))
    return sources

def check_environment(profile):
    deps = dict(torch="2.7.1+cu118", numpy="2.4.4", scipy="1.16.2", matplotlib="3.10.8") if profile == "gpu" else dict(torch="2.16.0+cpu", numpy="2.3.5", scipy="1.17.0")
    print("Python:", sys.version.split()[0])
    ok = True
    for name, expected in deps.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = "not installed"
        same = actual == expected
        print(f"{name}: {actual} (reference {expected}) — {'match' if same else 'different/missing'}")
        ok &= same
    print("Dependency metadata only: CUDA hardware, driver and runtime execution have not been tested.")
    return ok

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", choices=("gpu", "cpu"), help="Also compare installed distributions against the corresponding reference profile")
    args = parser.parse_args()
    verify()
    return 0 if not args.environment or check_environment(args.environment) else 2

if __name__ == "__main__":
    raise SystemExit(main())
