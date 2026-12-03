# Mean-aggregate ablation tables (10 seeds)

LaTeX mirrors `experiments_brittleness/docs/` but cells use **arithmetic mean** over seeds (medians stay in `docs/`).

**Files:** `ablation_onedim_means.tex`, `ablation_multid_means.tex`, `init_nugget_summary_onedim2_mean.tex`, `init_nugget_summary_multid2_mean.tex`, `init_nugget_summary_onedim2_noise_mean.tex`, `init_nugget_summary_multid2_noise_mean.tex`

**Regenerate** (repo root; `summary_ablation2` needs the `GPvPFN_Nov_26` env for `experiments_brittleness.data` / torch):

```powershell
python median_ablation.py --aggregate mean --docs experiments_brittleness/docs2
C:\Users\kianb\anaconda3\envs\GPvPFN_Nov_26\python.exe summary_ablation2.py --aggregate mean --docs experiments_brittleness/docs2
```

**Spot-check (mean ≠ median):**

1. **Ackley, D=40, N=800, noise 0.002, G0 RRMSE** (A1-style `ablation_multid_means.tex`): median ≈ 1.001 vs mean ≈ 1.002.
2. **Ackley, D=40, N=800, noise 0.08, P nugget** (A2-style `init_nugget_summary_multid2_mean.tex`): median ≈ `5.5e-05` vs mean ≈ `2.7e-03` (outlier seeds pull the mean up).

Sources: `experiments_brittleness/results/onedim_fullbench_20261123_165005`, `multid_fullbench_20261123_165005`.