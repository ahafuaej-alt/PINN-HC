# Training and validation

Run from the extracted archive root. Commands use Windows PowerShell.
The verification environment was Python 3.11.9, PyTorch 2.7.1+cu118,
NumPy 2.4.4, SciPy 1.16.2 and Matplotlib 3.10.8.

## Train the cube and family solvers

```powershell
$env:PYTHONUTF8 = '1'
$env:K1_NCOL = '8000'
$env:K1_OUT = 'out/cube_training'
python experiments/train_cube_pinn.py

$env:K1_OUT = 'out/family_training'
python experiments/train_family_pinn.py
```

The cube command uses 8,000 collocation points to reduce GPU memory
use. The programs save their own checkpoints, held-out metrics and plots.

## Evaluate the deposited weights

```powershell
$env:K1_OUT = 'out/cube_validation'
$env:K1_CKPT = 'results/model_final.pt'
python experiments/train_cube_pinn.py

$env:K1_OUT = 'out/family_validation'
$env:RUN_E1 = $env:RUN_E2 = $env:RUN_E3 = $env:RUN_E4 = '0'
$env:K1_RISE = $env:K1_DESC = $env:K1_ACT4 = $env:K1_GWNORM = '1'
$env:K1_EVAL_ONLY = '1'
$env:K1_CKPT = 'weights/e4_unified_spectral_gwn.pt'
python experiments/unified_model.py
```

## Verify eigenvalues and redraw Figure 19

```powershell
python verification/recompute_table8.py --out out/table8.json
python figures/draw_figure19.py --time 0.1 --out out/figure19
```

Table 8 uses the 44³ interior grid described in `MAPPING.md`.
The Figure 19 command uses the saved PINN, FEM and discrepancy grids;
the time can be selected from the 21 stored instants.
The executed notebooks preserve the evaluation code and original output
for Tables 4 and 6. The archive contains the corresponding metric records
and visual panels.
