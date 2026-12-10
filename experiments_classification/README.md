# Classification experiments

These scripts reproduce Section 4.5 and the one-dimensional Dirichlet example in Section 4.2.

GP+ turns classification into regression with the Dirichlet targets of Milios et al. One GP is fit per class. Each GP uses 16 restarts and L-BFGS with the GP+ defaults from the regression experiments. Kernels are Gaussian, power-exponential, and Matérn (nu = 0.5), with alpha_epsilon = 0.01. TabPFN v2.0 and v2.5 use their default classifiers. Predictions use 256 Monte Carlo samples. Metrics are training loss, accuracy, and ECE.

## Datasets

```
Script                              Data                        Inputs        Classes   Training sizes
benchmarks/run_electrical_grid.py   UCI 471, Electrical Grid    11            2         50, 100, 200, 300
benchmarks/run_truss_6d.py          Sharpe et al. (parquet)     6             2         50, 100, 200, 300
benchmarks/run_stellar.py           SDSS17 (CSV)                8             3         5, 10, 20, 30
benchmarks/run_steel_plates.py      UCI 198, Steel Plates       27            7         50, 100, 200
onedim/onedim_example.py            Fixed 1D sample             1             2         fixed sample
```

Each benchmark uses seeds 0-9. Electrical Grid and Steel Plates are downloaded with `ucimlrepo` on first run. Truss and Stellar are in `benchmarks/separate_datasets/`.

## Run

```
python run_all.py --rerun
python run_all.py --rerun --problems stellar onedim
python run_all.py --source results      # plot again without training
```

Results go to `results/classification_results/classification_new_results/`.

## Ablations and paper figures

```
cd benchmarks
python run_ablations.py --study optimizer --tag combined
python run_ablations.py --study alpha --alpha-optimizer lbfgs --alpha-sizes all --tag allsizes
python run_ablations.py --study restarts
python run_ablations.py --study optimizer --tag combined --paper-figure
python run_ablations.py --study alpha --tag allsizes --paper-figure
```

These compare Adam and L-BFGS, vary alpha_epsilon (Appendix B), evaluate all 16 restarts of every fit (Appendix C), and build the paper figures. Results go to `results/classification_results/classification_new_results/ablations/`.
