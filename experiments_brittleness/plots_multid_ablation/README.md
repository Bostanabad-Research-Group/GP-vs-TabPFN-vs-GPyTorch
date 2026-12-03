# Multi-D ablation figures (G0, L, LS, P)

Source bench: `experiments_brittleness/results/multid_fullbench_20261123_165005`.

## Layout

| Subfolder | Script | Description |
|-----------|--------|-------------|
| `figures/box_violin_G0_L_LS_P/` | `plot_multid_box_violin.py` | 3-panel box/violin (NLL, RRMSE, NIS) for every noisy cell |
| `figures/iter_loss_g0_l_ls_p/` | `loss_iter_plots.py --pair g0-l-ls-p --multid-only` | Four-arm training loss vs L-BFGS iteration (init 1, seed index 0) |
| `figures/iter_loss_g0_l/` | `loss_iter_plots.py --pair g0-l --multid-only` | G0 vs L iteration loss |
| `figures/iter_loss_g0_p/` | `loss_iter_plots.py --pair g0-p --multid-only` | G0 vs P |
| `figures/iter_loss_g0_l_p/` | `loss_iter_plots.py --pair g0-l-p --multid-only` | G0, L, P |

Fullbench JSON does not store per-iteration loss; iteration figures use sidecar `*_curves.json` caches (retrain one init per missing arm when allowed). Same σ grid as box/violin: **0.002** and **0.08** only (σ=0 cells omitted).

## Regenerate (repo root)

```powershell
# Box/violin (JSON only, fast)
py -3 experiments_brittleness/plot_multid_box_violin.py

# Multi-D iteration loss — all problems, four arms (may retrain; heavy)
py -3 loss_iter_plots.py --pair g0-l-ls-p --multid-only

# Plot only what is already cached (no training)
py -3 loss_iter_plots.py --pair g0-l-ls-p --multid-only --saved-only

# Single problem smoke (e.g. buckling)
py -3 loss_iter_plots.py --pair g0-l-ls-p --multid-only --problem buckling

# Pairwise multid iteration loss
py -3 loss_iter_plots.py --pair g0-l --multid-only
py -3 loss_iter_plots.py --pair g0-p --multid-only
py -3 loss_iter_plots.py --pair g0-l-p --multid-only
```

Use env `GPvPFN_Nov_26` when retraining (e.g. `C:\Users\kianb\anaconda3\envs\GPvPFN_Nov_26\python.exe`). The plotting script skips retrain while a Rosenbrock suite is already running on this machine.

## Naming

PNG stem pattern:

`{problem}_D{dim}_N{n_train}_sigma0p002_init1_seed0_g0_l_ls_p.png`

Curves cache: same stem with `_curves.json`.