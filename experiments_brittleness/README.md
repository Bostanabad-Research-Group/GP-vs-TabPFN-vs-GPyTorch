# R1 brittleness ablation suite (T-Brittle)

Sibling of `experiments_regression` / `experiments_BO`. Implements the factorial in
the Project design doc `r1-brittleness-table-design.md`: configs **A–E** (primary) plus
optional **F** (init-policy strip, off by default).

**Framing:** SoftClamp / log-scale / multi-start are **mitigation evidence**, not
algorithmic novelty. CISESI owns GP+ defaults; JMD owns this controlled ablation.

## Do not run until Kian says go

This folder is a **scaffold only**. Default CLI is dry-run (lists jobs, trains nothing).
Do **not** launch the full primary grid (~180 trainings) unless Kian authorizes Lab PC runs.

## Environment

Prefer conda env **`GPvPFN_Nov_26`** on KianLabPC:

```powershell
conda activate GPvPFN_Nov_26
cd C:\Users\kianb\Repos\GP-vs-TabPFN-vs-GPyTorch\experiments_brittleness
```

Reuse the repo’s existing GP+ (`gpplus.utils.train_eval_gp`) and GPyTorch
(`experiments_regression/gpytorch_train_eval.py`) trainers. Do not retarget an editable
`gpplus` install without asking.

## Layout

| File | Role |
|---|---|
| `defaults.py` | Trainer budget (L-BFGS, 16 inits, float64) — matched to regression |
| `configs.py` | Named configs A–F and what each toggles |
| `grid.py` | Minimal Problem × N × noise × seed cells |
| `data.py` | Data loaders (wraps `experiments_regression/load_experimental_data`) |
| `constraints_util.py` | SoftClamp → hard `Interval` swap (config D) |
| `initializers.py` | GP+ default vs “basic” all-Normal (config F) |
| `build_model.py` | Build ExactGP / GP+ models for each config |
| `train_cell.py` | One cell training + per-restart JSON / JSONL logging |
| `run_suite.py` | CLI over the grid (default **dry-run**; `--yes` to train) |
| `make_table.py` | Aggregate JSON → CSV / LaTeX sketch for T-Brittle |
| `results/` | Outputs (gitignored contents except `.gitkeep`) |

## Configs (short)

| ID | Stack |
|---|---|
| **A** | GPyTorch-default ExactGP (softplus / N(0,0.1) inits), 16 restarts |
| **B** | Full careful MLE: log10 + SoftClamp + 16 Sobol |
| **C** | −log (non-log ScaleKernel RBF + SoftClamp-style bounds where applicable) |
| **D** | −SoftClamp (hard `Interval` at SoftClamp numeric bounds) |
| **E** | −multi-start (`num_inits=1`; prefer free restart-0 from B via `--e-from-b`) |
| **F** | Optional: same as B, only nugget/init law changes (basic Normal vs GP+) |

## Problem grid (minimal)

| Problem | D (inputs) | train_size multipliers | N | noise | seeds |
|---|---|---|---|---|---|
| Griewank | 10 | 10, 40 | 100, 400 | 0, 0.08 | 3 |
| Buckling | 4 | 10, 40 | 40, 160 | 0, 0.08 | 3 |
| Wing | 10 continuous (SF, drop source) | 5, 20 | 50, 200 | 0, 0.08 | 3 |

Primary: 3 × 2 × 2 × 5 × 3 = **180** trainings. CLI flags shrink any axis.

## Example commands (later — not now)

```powershell
conda activate GPvPFN_Nov_26
cd C:\Users\kianb\Repos\GP-vs-TabPFN-vs-GPyTorch\experiments_brittleness

# List primary jobs only (safe; no training)
python run_suite.py --dry-run

# Shrink for a future smoke (still requires --yes)
python run_suite.py --configs B --problems wing --train-sizes 5 --noises 0.08 --seeds 0 --yes

# Free E-from-B (skip dedicated E jobs; score restart-0 of B offline)
python run_suite.py --e-from-b --yes

# Optional F strip (off unless requested)
python run_suite.py --configs F --f-strip --yes

# Build T-Brittle CSV / LaTeX sketch from results/
python make_table.py --results-dir results
```

Design reference (Project store): `docs/r1-brittleness-table-design.md`.
Novelty split: `docs/novelty-vs-cisesi.md`.
