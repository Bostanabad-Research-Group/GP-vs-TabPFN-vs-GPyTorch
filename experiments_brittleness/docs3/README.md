# Ablation LaTeX tables (Overleaf)

Canonical inputs: `experiments_brittleness/results/onedim_fullbench_20261123_165005` and `multid_fullbench_20261123_165005`.

| File | Description |
|------|-------------|
| `ablation_single.tex` | 1D full-arm slash table (median over 10 seeds) |
| `ablation_single_mean.tex` | 1D full-arm slash table (mean over 10 seeds) |
| `ablation_single_nugget.tex` | 1D init / nugget summary (median) |
| `ablation_single_noise.tex` | 1D init / learned-noise ratio summary (median) |
| `ablation_single_noise_mean.tex` | 1D init / learned-noise ratio summary (mean) |
| `ablation_multi.tex` | Multi-D slash table (median) |
| `ablation_multi_mean.tex` | Multi-D slash table (mean) |
| `ablation_multi_nugget.tex` | Multi-D init / nugget summary (median) |
| `ablation_multi_noise.tex` | Multi-D init / learned-noise ratio summary (median) |
| `ablation_multi_noise_mean.tex` | Multi-D init / learned-noise ratio summary (mean) |

## Regenerate

From the repository root:

```powershell
python median_ablation.py --docs docs3
python median_ablation.py --aggregate mean --docs docs3
python summary_ablation2.py --docs docs3
python summary_ablation2.py --aggregate mean --docs docs3
```

`--docs docs3` resolves to this folder and writes the Overleaf filenames above (not `ablation_onedim_medians.tex` or `init_nugget_summary_*.tex`).