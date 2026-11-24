# MAP-revised figure size check vs originals

Original pipeline figsize for benchmarks: `(12, 3 * n_rows)` with `dpi=200`, `bbox_inches='tight'` (unchanged).
Log-scale keeps existing `fig_width_min=14` / `2.4 * n_models` rule.

## Per-problem PDF MediaBox (points)

| File | Original W×H | MAP-revised W×H | ΔW | ΔH |
|---|---:|---:|---:|---:|
| `ackley_xdim20_gpplus_comparison_NCRPS.pdf` | 852.1×411.8 | 852.5×411.6 | +0.4 | -0.2 |
| `ackley_xdim20_gpplus_comparison_NIS.pdf` | 852.1×411.8 | 852.5×411.6 | +0.4 | -0.2 |
| `ackley_xdim20_gpplus_comparison_RRMSE.pdf` | 852.1×411.8 | 852.5×411.6 | +0.5 | -0.2 |
| `ackley_xdim40_gpplus_comparison_NCRPS.pdf` | 852.1×411.8 | 852.5×411.6 | +0.5 | -0.2 |
| `ackley_xdim40_gpplus_comparison_NIS.pdf` | 852.5×411.6 | 852.5×411.0 | +0.0 | -0.6 |
| `ackley_xdim40_gpplus_comparison_RRMSE.pdf` | 852.1×411.8 | 852.5×411.6 | +0.4 | -0.2 |
| `borehole_xdim8_gpplus_comparison_NCRPS.pdf` | 852.1×411.8 | 852.5×411.6 | +0.4 | -0.2 |
| `borehole_xdim8_gpplus_comparison_NIS.pdf` | 852.1×411.8 | 852.5×411.6 | +0.5 | -0.2 |
| `borehole_xdim8_gpplus_comparison_RRMSE.pdf` | 852.1×411.8 | 852.5×411.6 | +0.4 | -0.2 |
| `buckling_xdim4_gpplus_comparison_NCRPS.pdf` | 852.1×411.8 | 852.5×411.6 | +0.4 | -0.2 |
| `buckling_xdim4_gpplus_comparison_NIS.pdf` | 852.5×411.8 | 852.4×411.6 | -0.1 | -0.2 |
| `buckling_xdim4_gpplus_comparison_RRMSE.pdf` | 852.1×411.8 | 852.5×411.6 | +0.4 | -0.2 |
| `dixonprice_xdim40_gpplus_comparison_NCRPS.pdf` | 852.1×411.7 | 852.5×411.2 | +0.5 | -0.5 |
| `dixonprice_xdim40_gpplus_comparison_NIS.pdf` | 852.5×411.8 | 852.5×411.6 | +0.0 | -0.2 |
| `dixonprice_xdim40_gpplus_comparison_RRMSE.pdf` | 852.1×411.8 | 852.5×411.6 | +0.4 | -0.2 |
| `griewank_xdim20_gpplus_comparison_NCRPS.pdf` | 852.1×411.8 | 852.5×411.6 | +0.4 | -0.2 |
| `griewank_xdim20_gpplus_comparison_NIS.pdf` | 852.5×411.8 | 852.5×411.6 | -0.0 | -0.2 |
| `griewank_xdim20_gpplus_comparison_RRMSE.pdf` | 852.1×411.8 | 852.5×411.6 | +0.4 | -0.2 |
| `rosenbrock_xdim80_gpplus_comparison_NCRPS.pdf` | 852.1×411.4 | 852.5×410.8 | +0.4 | -0.6 |
| `rosenbrock_xdim80_gpplus_comparison_NIS.pdf` | 852.5×411.8 | 852.4×411.6 | -0.1 | -0.2 |
| `rosenbrock_xdim80_gpplus_comparison_RRMSE.pdf` | 852.1×411.8 | 852.5×411.6 | +0.4 | -0.2 |
| `wing_xdim10_gpplus_comparison_NCRPS.pdf` | 852.1×411.8 | 852.5×411.6 | +0.4 | -0.2 |
| `wing_xdim10_gpplus_comparison_NIS.pdf` | 852.1×411.8 | 852.5×410.9 | +0.4 | -0.9 |
| `wing_xdim10_gpplus_comparison_RRMSE.pdf` | 852.1×411.8 | 852.5×411.6 | +0.4 | -0.2 |
| `zakharov_xdim20_gpplus_comparison_NCRPS.pdf` | 852.1×411.8 | 852.5×411.6 | +0.4 | -0.2 |
| `zakharov_xdim20_gpplus_comparison_NIS.pdf` | 852.1×411.8 | 852.5×411.6 | +0.4 | -0.2 |
| `zakharov_xdim20_gpplus_comparison_RRMSE.pdf` | 852.1×411.7 | 852.5×411.1 | +0.4 | -0.6 |

## Notes

- Width can grow slightly vs 5-arm originals because MAP adds an x-axis arm and `bbox_inches='tight'` hugs longer tick labels; **figsize is unchanged**.
- Height should stay near the original ~2-row stack (~400–420 pt).

## Composite Overleaf PNGs (reference only)

Archived composites under DATA BIN (not regenerated as montages; Overleaf uses per-problem panels):

- `RRMSE_Figure1.png`: 1183×1294 px
- `NIS_Figure2.png`: 1139×1298 px
- `Rosenbrock_Figure3.png`: 1944×722 px

## Skipped figure families (no MAP results on LabPC)

- Classification: no `*MAP*` under `classification_results/`.
- BO: MAP not part of BO suite; leave BO revision figures as-is.
- 1D A22 paper examples: no MAP 1D dumps.

