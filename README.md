# Scaling PINN for Transient Heat Conduction

**From a 2D Model to a 3D Solver and a Unified Model for a Family of Domains**

Daniil S. Belkin, Adnan F. Alhaj Hasan, Anastasia P. Koroleva

Research companion and computational materials for an unpublished manuscript. No article DOI is assigned.

## Start here

- **Interactive companion:** [Open the live scientific website](https://ahafuaej-alt.github.io/PINN-HC/). The static site is also available locally at `docs/index.html`; it uses no external libraries.
- **Corrected final solver and fixed-checkpoint evaluation:** `release_solver/`.
- **Recorded configurations and references:** `docs/data/S01_training_configurations.csv` and `docs/data/S02_reference_evaluation.csv`.
- **Source-to-result map:** `MAPPING.md` (current 26-figure numbering).
- **Historical experiment sources and evidence:** `experiments/`, `src/`, `verification/editorial_evidence/`, `results/`, `weights/`, `figures/`. They retain their original file numbering and observed outputs; use the corrected solver for new unified evaluations.
- **Verification and limitations:** [Verification of reported results](VERIFICATION.md), [release scope](docs/RELEASE_SCOPE.md), and [historical curved-domain figures](CURVED_DOMAIN_EXPERIMENTS.md).
- **Archive provenance:** [Initial deposit and checksums](PROVENANCE.md).

## Reproduce the final model without retraining

Use a new virtual environment. The tested CPU environment is listed in `requirements.txt`; the historical supplied environment is in `requirements-historical.txt`.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p test_release_solver.py -v
python -m release_solver.evaluate --out out/family_evaluation.json
python -m release_solver.baseline_diagnostic --out out/baseline_diagnostics.json
python -m release_solver.build_companion_data --out out/companion_numerics.json
```

Expected final mean: 0.194606% across seven training domains. Reduced-height cylinder (R=0.5, H=0.7): 8.805419% with explicit membership and corrected descriptors. The original weights are unchanged. Output paths must be new.

New training is optional: `python -m release_solver.train --smoke --device cpu --out out/smoke` tests execution. Omit `--smoke` for the nominal seven-domain training configuration; choose a fresh output directory and appropriate computational resources. A new run is not the historical run and is not required to reproduce the fixed-weight results.

## Evidence distinctions

The 2D FEM comparison and curved specialist results are recorded experimental observations; the corresponding original PINN weights are unavailable. Historical ablation figures include digitized values. The corrected evaluation and companion arrays are newly calculated with fixed deposited weights. No arbitrary-geometry generalization claim is made. The interactive explorer uses stored discrete time instants, not live inference.

See `LICENSE` for MIT (software) and CC BY 4.0 (original research materials) terms and `CITATION.cff` for software citation metadata.
