"""Prepare fresh inputs for a full-budget rerun. Does not launch training or inference."""
import argparse
from pathlib import Path
import shutil
from preflight import ROOT, sha, verify

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="New directory outside the deposited package")
    args = p.parse_args()
    dest = args.output.resolve()
    if dest.exists() or dest.is_relative_to(ROOT):
        p.error("Choose a nonexistent directory outside the deposited package")
    sources = verify()
    relative_paths = (
        "series_a.py",
        "A_evaluation_points.npz",
        "original/train_family_pinn.py",
        "original/e4_unified_spectral_gwn.pt",
    )
    dest.mkdir(parents=True, exist_ok=False)
    for rel in relative_paths:
        source = ROOT / "full_budget" / rel
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha(target) != sources["full_budget/" + rel]:
            raise RuntimeError(f"Copied file hash mismatch: {rel}")
    print(f"Fresh input directory prepared: {dest}")
    print("No model was executed. After installing dependencies, run series_a.py --baseline in this directory before any optional --train run.")

if __name__ == "__main__":
    main()
