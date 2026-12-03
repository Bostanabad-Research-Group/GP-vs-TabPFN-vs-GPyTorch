# Brittleness ablation suite (additive GPyTorch → GP+)

Sibling of `experiments_regression`. **Framing (2026-11-20):** base = bad /
default GPyTorch MLE, then **add** levers toward the full GP+ package.
Leave-one-out from careful B is superseded (legacy IDs A–E kept for old dumps only).

Primary configs: **G0 → L → LS → LSI → P** (see `configs.py`).

Also includes **Fig. 1 1D toys** + **2D LML landscapes** (opt_study A__12 path:
ω × log10 outputscale vs lengthscale × σ² at fixed nugget).

## Environment

```powershell
conda activate GPvPFN_Nov_26
cd C:\Users\kianb\Repos\GP-vs-TabPFN-vs-GPyTorch\experiments_brittleness
```

LML landscapes import
`C:\Users\kianb\Repos\gp-private\experiments_opt_study\lml_surface_change_of_variables.py`.

## Configs

| ID | Meaning |
|---|---|
| **G0** | GPyTorch defaults (softplus, 16× N(0,0.1)) |
| **L** | + log10 reparam only (hard Interval at SoftClamp numeric bounds) |
| **LS** | + log + SoftClamp |
| **LSI** | + log + SoftClamp + GP+ Sobol typed inits |
| **P** | Full GP+ package (`train_eval_gp`) |

Optional: **G1** (G0 with 1 init), **F** (nugget init-policy strip).

## Grids

**Multi-D (primary):** wing / buckling / griewank × 2 N × 2 noise × 3 seeds × 5 configs.

**Fig.1 1D:** discontinuity, triangle_wave, chirp, localized_bump, damped_sine —
N=20, noise=0, 3 seeds × 5 configs.

**LML:** same 1D toys; stacked transformed vs original search-space contours.

## Commands

```powershell
# Dry-run additive multi-D
python run_suite.py --dry-run

# Full additive multi-D
python run_suite.py --yes --results-dir results\additive_G0_P_<stamp>

# Fig.1 1D train cells only
python run_suite.py --onedim --yes --results-dir results\onedim_additive_<stamp>

# LML landscapes only (opt_study path)
python run_suite.py --lml-only --yes --results-dir results\onedim_additive_<stamp>

# 1D train + LML
python run_suite.py --onedim --lml --yes --results-dir results\onedim_additive_<stamp>
```

## Logging

Per-restart fields are written for GPyTorch (G0/G1) and GP+ arms into cell JSON +
`restarts.jsonl`: `nll`, `noise` / `noise_init`, and (GP+ only) lengthscale /
outputscale snapshots (`outputscale`, `raw_outputscale`, `lengthscales`,
`raw_lengthscales`, optional `cont_lengthscale_*` / `*_init` counterparts).
GP+ cells also get a sidecar `{slug}_GP_Trainer_Analysis.json` with full
`initial_parameters` / `final_parameters` per init (same shape as
`experiments_regression` trainer analysis). Aggregate with `make_table.py`;
init–θ agreement audits: `audit_init_agreement.py`.
