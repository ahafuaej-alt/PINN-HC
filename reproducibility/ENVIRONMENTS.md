# Computational environments

Use separate virtual environments for each workload. Exact versions below come from the retained records; availability of matching wheels and hardware must be established locally.

## Read-only inspection

Python 3.11 or newer suffices for preflight.py, summarize_records.py and prepare_full_budget.py. These do not import scientific dependencies or load weights.

## Original corrected CPU solver

The root [requirements.txt](../requirements.txt) records Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8. With a matching Python and CPU wheel, from the repository root:

```bash
python -m venv .venv-pinn-cpu
# Linux/macOS:
source .venv-pinn-cpu/bin/activate
# Windows PowerShell alternative: .venv-pinn-cpu\Scripts\Activate.ps1
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.10.0+cpu"
python -m pip install -r requirements.txt
```

See the original recorded regression checks in [VERIFICATION.md](../VERIFICATION.md). This environment is distinct from the separate CPU workload below.

## Additional GPU and CPU experiments

Run the standard-library-only package check from this directory:

    python preflight.py

Optional dependency metadata checks are available with python preflight.py --environment gpu or --environment cpu; they do not import PyTorch, perform inference, or train a model.

For the full-budget and reduced-budget GPU experiments, the recorded environment is Python 3.11.9, RTX 3070, CUDA 11.8, PyTorch 2.7.1+cu118, NumPy 2.4.4 and SciPy 1.16.2. Create and activate a fresh Python 3.11 virtual environment. Install the matching CUDA PyTorch build first (if available for your platform and compatible driver), then the other dependencies:

    python -m pip install --index-url https://download.pytorch.org/whl/cu118 "torch==2.7.1+cu118"
    python -m pip install -r requirements-gpu-run.txt
    python preflight.py --environment gpu

The added Matplotlib pin (3.10.8) is from the repository's historical requirements, because the imported original family source requires Matplotlib; the additional GPU runs did not independently record its exact version. requirements-gpu.txt is the original recovered dependency list, preserved unchanged. The installation instructions have not been executed in this review environment.

For the CPU timing comparison, the retained cost.log records Python 3.12.16, Linux, PyTorch 2.16.0+cpu, NumPy 2.3.5 and SciPy 1.17.0. requirements-cpu-checks.txt records these versions, not a fully validated environment lock or a guarantee of wheel availability; install the matching CPU build first if available. The processor model was not recorded. Other CPU checks do not all record a complete environment. Timings depend on the machine and software. Use the retained logs and CSVs to reproduce the reported tables without new computations.

For CPU checks, create a separate environment with the recorded Python version, then install the matching CPU-only PyTorch wheel, if available, followed by the other requirements:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.16.0+cpu"
python -m pip install -r requirements-cpu-checks.txt
python preflight.py --environment cpu
```

The dependency check is metadata-only. It does not establish hardware or runtime availability. If the matching software is unavailable, inspect the archived numerical records directly.

## Historical dependencies

The [historical requirements](../requirements-historical.txt) are separate from the current solver. The executed 2D notebook imports the SiriusPhysNet sampler; its exact historical version was not recovered. See [LIMITATIONS.md](LIMITATIONS.md).

The instrumented full-budget seed-42 repetition and six paired configurations use the recorded FP64 CUDA environment detailed in [environment.json](controlled_experiments/records/environment.json). See also the [experimental protocol](controlled_experiments/README.md).
