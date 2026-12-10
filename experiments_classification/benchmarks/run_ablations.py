"""Classification ablations and paper figures.

Studies (each uses the train sizes, seeds and splits of the run_*.py scripts):
    optimizer  Adam vs L-BFGS, with TabPFN for the main figure
    alpha      sensitivity to alpha_epsilon (Appendix B)
    restarts   test metrics of all 16 restarts of every fit (Appendix C)

Reproduce the paper:
    python run_ablations.py --study optimizer --tag combined
    python run_ablations.py --study alpha --alpha-optimizer lbfgs --alpha-sizes all --tag allsizes
    python run_ablations.py --study restarts
    python run_ablations.py --study optimizer --tag combined --paper-figure
    python run_ablations.py --study alpha --tag allsizes --paper-figure

Results go to results/classification_results/classification_new_results/ablations/.
See the classification README for the outputs and the other options.
"""

import argparse
import copy
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from result_paths import new_results  # noqa: E402

from gpc_benchmark import LBFGS_DEFAULTS, DatasetSpec, run_sweep, save_results  # noqa: E402

DATASETS = ["electrical_grid", "truss_6d", "stellar", "steel_plates"]

ALPHA_VALUES = [0.001, 0.003, 0.01, 0.03, 0.1]
ALPHA_KERNELS = ["gaussian"]
RESTART_KERNELS = ["gaussian", "powerexp", "matern_0.5_gpplus"]
FAR_RTOL = 0.01  # restart counts as a worse optimum if its loss is >1% above the best
OPTIMIZER_KERNELS = None  # None keeps the run script's kernels

ABLATION_ROOT = os.path.join(str(new_results("classification")), "ablations")

METRICS = ["accuracy", "ece"]


def _load_module(name):
    if name == "electrical_grid":
        import run_electrical_grid as mod
    elif name == "truss_6d":
        import run_truss_6d as mod
    elif name == "stellar":
        import run_stellar as mod
    elif name == "steel_plates":
        import run_steel_plates as mod
    else:
        raise ValueError(f"Unknown dataset {name!r}. Expected one of {DATASETS}.")
    return mod


def _loader_cfg(mod):
    return getattr(mod, "DATA_CONFIG", None) or getattr(mod, "DATA_PATHS", None)


def _script_val_fraction(base):
    return max((es or {}).get("val_fraction", 0.0) for es in base["early_stopping"])


def _adam(base):
    return [{"name": "adam", **a} for a in base["adam"]]


def _lbfgs():
    return [{"name": "lbfgs", **LBFGS_DEFAULTS}]


def optimizer_sweep(base, kernels=None, adam_early_stopping=False, run_tabpfn=True):
    sweep = copy.deepcopy(base)
    sweep.pop("adam")
    sweep["optimizers"] = _adam(base) + _lbfgs()
    sweep["reserve_val_fraction"] = _script_val_fraction(base)
    if not adam_early_stopping:
        sweep["early_stopping"] = [None]
    if kernels:
        sweep["kernels"] = list(kernels)
    sweep["run_tabpfn"] = run_tabpfn
    return sweep


def alpha_sweep(base, alphas, optimizer, kernels=None, sizes="ends",
                adam_early_stopping=False, run_tabpfn=False):
    sweep = copy.deepcopy(base)
    sweep.pop("adam")
    sweep["optimizers"] = _adam(base) if optimizer == "adam" else _lbfgs()
    sweep["reserve_val_fraction"] = _script_val_fraction(base)
    if not adam_early_stopping:
        sweep["early_stopping"] = [None]
    sweep["alpha_epsilon"] = list(alphas)
    sweep["kernels"] = list(kernels or ALPHA_KERNELS)
    if sizes == "ends":
        sweep["train_sizes"] = sorted({min(base["train_sizes"]), max(base["train_sizes"])})
    sweep["run_tabpfn"] = run_tabpfn
    return sweep


def restart_sweep(base, kernels=None):
    sweep = copy.deepcopy(base)
    sweep.pop("adam")
    sweep["optimizers"] = _lbfgs()
    sweep["reserve_val_fraction"] = _script_val_fraction(base)
    sweep["early_stopping"] = [None]
    sweep["kernels"] = list(kernels or RESTART_KERNELS)
    sweep["run_tabpfn"] = False
    sweep["restart_metrics"] = True
    return sweep


# Folder name for this invocation: "<study>" or "<study>_<tag>"
STUDY_FOLDER = {}


def study_dir(study):
    return os.path.join(ABLATION_ROOT, STUDY_FOLDER.get(study, study))


# Merge raw results from several ablation folders into the current study folder.
# TabPFN rows are taken from the first folder that has them; rows for
# drop_kernels are removed.
def combine(study, folders, datasets, drop_kernels):
    for name in datasets:
        frames, have_tabpfn = [], False
        for folder in folders:
            path = os.path.join(ABLATION_ROOT, folder, name, f"{name}_raw.csv")
            if not os.path.exists(path):
                print(f"[skip] {path} not found")
                continue
            df = pd.read_csv(path)
            is_gp = df["model"] == "GP+"
            if have_tabpfn:
                df = df[is_gp]
            have_tabpfn = have_tabpfn or (~is_gp).any()
            if drop_kernels:
                df = df[~(df["model"].eq("GP+") & df["kernel"].isin(drop_kernels))]
            frames.append(df)
        if not frames:
            continue
        merged = pd.concat(frames, ignore_index=True)
        keys = ["model", "optimizer", "kernel", "alpha_epsilon", "train_size", "seed"]
        dup = merged.duplicated(subset=[k for k in keys if k in merged], keep="last")
        if dup.any():
            print(f"[note] {name}: {int(dup.sum())} duplicate rows; keeping the later folder's")
            merged = merged[~dup]
        rows = merged.where(merged.notna(), None).to_dict("records")
        save_results(rows, name, os.path.join(study_dir(study), name))


def run_study(study, args):
    for name in args.datasets:
        mod = _load_module(name)
        if study == "optimizer":
            sweep = optimizer_sweep(mod.SWEEP, args.kernels or OPTIMIZER_KERNELS,
                                    args.adam_early_stopping, not args.no_tabpfn)
        elif study == "restarts":
            sweep = restart_sweep(mod.SWEEP, args.kernels)
        else:
            sweep = alpha_sweep(mod.SWEEP, args.alphas, args.alpha_optimizer,
                                args.kernels, args.alpha_sizes,
                                args.adam_early_stopping, args.with_tabpfn)
        spec = DatasetSpec(
            name=mod.SPEC.name,
            output_dir=os.path.join(study_dir(study), name),
            loader=mod.SPEC.loader,
            test_mode=mod.SPEC.test_mode,
            test_size=mod.SPEC.test_size,
        )
        print(f"\n##### {study} study: {name}", flush=True)
        run_sweep(spec, sweep, loader_cfg=_loader_cfg(mod))


# ----------------------------------------------------------------------------
# Reports
# ----------------------------------------------------------------------------

def _load_raw(study, datasets):
    frames = []
    for name in datasets:
        path = os.path.join(study_dir(study), name, f"{name}_raw.csv")
        if os.path.exists(path):
            df = pd.read_csv(path)
            df.insert(0, "dataset", name)
            frames.append(df)
        else:
            print(f"[skip] {path} not found")
    return pd.concat(frames, ignore_index=True) if frames else None


def _md_table(df, floatfmt="{:.4g}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def optimizer_report(datasets):
    raw = _load_raw("optimizer", datasets)
    if raw is None:
        return
    gp = raw[raw["model"] == "GP+"].copy()
    keys = ["dataset", "kernel", "train_size", "seed"]
    wide = gp.pivot_table(index=keys, columns="optimizer",
                          values=METRICS + ["loss", "train_time"], aggfunc="first")
    out = []
    for (dataset, kernel, n), grp in wide.groupby(level=[0, 1, 2]):
        row = {"dataset": dataset, "kernel": kernel, "N": n}
        same = True
        for m in METRICS:
            a, b = grp[(m, "adam")], grp[(m, "lbfgs")]
            d = (b - a).dropna()
            seed_std = max(a.std(), b.std())
            row[f"{m}_adam"] = a.mean()
            row[f"{m}_lbfgs"] = b.mean()
            row[f"d_{m}"] = d.mean()
            row[f"d_{m}_std"] = d.std()
            row[f"seed_std_{m}"] = seed_std
            same &= bool(abs(b.mean() - a.mean()) <= seed_std)
        row["loss_adam"] = grp[("loss", "adam")].mean()
        row["loss_lbfgs"] = grp[("loss", "lbfgs")].mean()
        row["time_adam_s"] = grp[("train_time", "adam")].mean()
        row["time_lbfgs_s"] = grp[("train_time", "lbfgs")].mean()
        row["within_1_std"] = "yes" if same else "NO"
        out.append(row)
    table = pd.DataFrame(out)

    fail = (gp.groupby(["dataset", "kernel", "optimizer"])
              .agg(fits=("seed", "size"),
                   inits_failed=("n_inits_failed", "sum"),
                   inits_far_from_best=("n_inits_far_from_best", "sum"),
                   lbfgs_abnormal=("n_lbfgs_abnormal", "sum"),
                   spread_median=("restart_loss_spread", "median"))
              .reset_index())
    num_inits = int(gp["num_inits"].dropna().iloc[0]) if gp["num_inits"].notna().any() else None
    if num_inits:
        fail["total_inits"] = fail["fits"] * num_inits

    n_rows, n_same = len(table), int((table["within_1_std"] == "yes").sum())
    text = [
        "# Step 1: Adam vs L-BFGS",
        "",
        "Decision rule: mean accuracy and ECE within one seed standard deviation at every N,",
        "and no meaningful difference in failure rate.",
        "",
        f"**{n_same} of {n_rows} (dataset, kernel, N) cells meet the accuracy/ECE criterion.**",
        "",
        "d_* = L-BFGS minus Adam, paired by seed (mean and std of the per-seed difference).",
        "seed_std_* = the larger of the two optimizers' std over seeds.",
        "Times are wall time per fit (all restarts), seconds.",
        "",
        _md_table(table),
        "",
        "## Restart failures and spread",
        "",
        "inits_failed: restarts that errored or returned a non-finite loss.",
        "inits_far_from_best: valid restarts ending more than 1% (of max(|best|, 1))",
        "above the best restart. lbfgs_abnormal: scipy ABNORMAL_TERMINATION (line search).",
        "spread_median: median over fits of (worst - best) restart loss.",
        "",
        _md_table(fail),
        "",
    ]
    if "stopped_epoch" in gp and gp["stopped_epoch"].notna().any():
        text += ["Early stopping fired in "
                 f"{int(gp['stopped_epoch'].notna().sum())} of "
                 f"{int((gp['optimizer'] == 'adam').sum())} Adam fits.", ""]
    _write_report("optimizer", text, table, fail)


def alpha_report(datasets):
    raw = _load_raw("alpha", datasets)
    if raw is None:
        return
    gp = raw[raw["model"] == "GP+"].copy()
    agg = (gp.groupby(["dataset", "kernel", "train_size", "alpha_epsilon"])
             .agg(accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
                  ece_mean=("ece", "mean"), ece_std=("ece", "std"),
                  test_mnll_mean=("test_mnll", "mean"),
                  train_mnll_mean=("train_mnll", "mean"),
                  loss_mean=("loss", "mean"), loss_std=("loss", "std"))
             .reset_index())

    picks = []
    for (dataset, kernel, n), grp in agg.groupby(["dataset", "kernel", "train_size"]):
        best_ece = grp.loc[grp["ece_mean"].idxmin()]
        best_acc = grp.loc[grp["accuracy_mean"].idxmax()]
        milios = grp.loc[grp["train_mnll_mean"].idxmin()]
        at_001 = grp[np.isclose(grp["alpha_epsilon"], 0.01)]
        near = ""
        if not at_001.empty:
            r = at_001.iloc[0]
            near = "yes" if r["ece_mean"] <= best_ece["ece_mean"] + best_ece["ece_std"] else "NO"
        picks.append({
            "dataset": dataset, "kernel": kernel, "N": n,
            "best_ece_alpha": best_ece["alpha_epsilon"],
            "best_acc_alpha": best_acc["alpha_epsilon"],
            "train_mnll_pick": milios["alpha_epsilon"],
            "0.01_within_1std_of_best_ece": near,
        })
    picks = pd.DataFrame(picks)

    text = [
        "# Step 2: alpha_epsilon ablation",
        "",
        "train_mnll_pick: alpha_epsilon with the lowest mean training MNLL",
        "(predictive class probabilities on the training points). Check this against",
        "the exact selection criterion stated by Milios et al. before citing it.",
        "",
        _md_table(picks),
        "",
        "## Per-alpha results (mean over seeds)",
        "",
        "loss_mean is the training loss L on the transformed targets. Its value is",
        "not comparable across alpha_epsilon as a model-selection score; a systematic",
        "trend with alpha_epsilon is the point of plan item 3.",
        "",
        _md_table(agg),
        "",
    ]
    _write_report("alpha", text, agg, picks)
    _alpha_figure(agg)


def _write_report(study, text, *tables):
    out_dir = os.path.join(study_dir(study), "summary")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(text))
    for i, t in enumerate(tables):
        t.to_csv(os.path.join(out_dir, f"report_table_{i + 1}.csv"), index=False)
    print(f"Saved {path}")


def _alpha_figure(agg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    datasets = [d for d in DATASETS if d in set(agg["dataset"])]
    rows = [("loss_mean", r"$\mathcal{L}$"), ("accuracy_mean", "Acc"),
            ("ece_mean", "ECE")]
    fig, axarr = plt.subplots(len(rows), len(datasets), squeeze=False,
                              figsize=(3.4 * len(datasets), 2.0 * len(rows)))
    for c, dataset in enumerate(datasets):
        sub = agg[agg["dataset"] == dataset]
        for r, (col, label) in enumerate(rows):
            ax = axarr[r][c]
            for n, grp in sub.groupby("train_size"):
                grp = grp.sort_values("alpha_epsilon")
                ax.plot(grp["alpha_epsilon"], grp[col], marker="o", label=f"N={n}")
            ax.set_xscale("log")
            ax.axvline(0.01, color="0.6", linestyle=":", linewidth=1)
            ax.grid(alpha=0.3, linewidth=0.6)
            if c == 0:
                ax.set_ylabel(label)
            if r == 0:
                ax.set_title(dataset)
                ax.legend(fontsize=8, frameon=False)
            if r == len(rows) - 1:
                ax.set_xlabel(r"$\alpha_\epsilon$")
    fig.tight_layout()
    out_dir = os.path.join(study_dir("alpha"), "summary")
    path = os.path.join(out_dir, "alpha_ablation.pdf")
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def optimizer_figures(datasets):
    import importlib
    import plot_gpc_comparison as plotter
    # Fresh copy so settings from an earlier figure in the same session don't carry over
    plotter = importlib.reload(plotter)

    root = study_dir("optimizer")
    plotter.SUMMARY_CSVS = [
        (os.path.join(root, name, f"{name}_summary.csv"), name) for name in datasets
    ]
    plotter.OUTPUT_DIR = os.path.join(root, "plots_per_dataset")
    plotter.PAPER_DIR = os.path.join(root, "summary")
    plotter.PAPER_DATASETS = list(datasets)
    plotter.HIDDEN_AXES = ["val_fraction", "val_patience", "val_check_every"]
    plotter.PAPER_METRICS = ["train_loss", "accuracy", "ece", "training_time"]
    plotter.main()


# Main classification figure: L-BFGS GP+ fits and TabPFN only, written to
# <study folder>/paper/ as a grid, a legend and one PDF per panel.
def paper_figure(datasets, optimizer="lbfgs"):
    import importlib
    import plot_gpc_comparison as plotter
    # Fresh copy so settings from an earlier figure in the same session don't carry over
    plotter = importlib.reload(plotter)

    out = os.path.join(study_dir("optimizer"), "paper")
    os.makedirs(out, exist_ok=True)
    csvs = []
    for name in datasets:
        path = os.path.join(study_dir("optimizer"), name, f"{name}_summary.csv")
        if not os.path.exists(path):
            print(f"[skip] {path} not found")
            continue
        df = pd.read_csv(path)
        df = df[(df["model"] != "GP+") | (df["optimizer"] == optimizer)]
        dest = os.path.join(out, f"{name}_summary.csv")
        df.to_csv(dest, index=False)
        csvs.append((dest, name))
    plotter.SUMMARY_CSVS = csvs
    plotter.PAPER_DATASETS = [n for _, n in csvs]
    plotter.PAPER_DIR = out
    plotter.WRITE_PER_DATASET = False
    plotter.PAPER_METRICS = ["train_loss", "accuracy", "ece"]
    plotter.HIDDEN_AXES = ["optimizer", "val_fraction", "val_patience", "val_check_every"]
    plotter.KERNEL_DISPLAY["matern_0.5_gpplus"] = "Matérn 0.5"
    plotter.SHOW_ERRORBARS = True
    plotter.X_DODGE = 0.0   # all models plotted at the exact training size
    plotter.KERNEL_LINESTYLES = None
    # Same naming and styling as the regression figures
    plotter.LABEL_RENAME = {
        "GP+ (RBF)": "GP+",
        "GP+ (PowerExp)": "GP+ (PE)",
        "GP+ (Matérn 0.5)": "GP+ (Matérn)",
        "TabPFN v2.0": "PFN 2.0",
        "TabPFN v2.5": "PFN 2.5",
    }
    plotter.STYLE_OVERRIDES = {
        "GP+":          ("#2ca02c", "^", ":"),
        "GP+ (PE)":     ("#ff7f0e", "s", ":"),
        "GP+ (Matérn)": ("#1f77b4", "o", ":"),
        "PFN 2.0":      ("#d62728", "D", ":"),
        "PFN 2.5":      ("#9467bd", "v", ":"),
    }
    plotter.LEGEND_ORDER = ["GP+", "GP+ (PE)", "GP+ (Matérn)", "PFN 2.0", "PFN 2.5"]
    # Same file names the paper's classification_results.tex already uses
    plotter.PANEL_NAME_FORMAT = "{dataset}_performance_{metric}_notitle"
    plotter.PANEL_METRIC_NAMES = {"train_loss": "nll", "accuracy": "acc", "ece": "ece"}
    plotter.LEGEND_FILENAME = "legend_classification.pdf"
    plotter.PANEL_EXPORT = True
    plotter.PANEL_DIR = os.path.join(out, "panels")
    plotter.main()


# Appendix figure for the alpha_epsilon ablation, in the same style as the main
# figure: datasets as columns, Acc and ECE as rows, one dotted line per alpha.
# Also writes the ECE rank table (alpha_ece_ranks.csv / .tex).
ALPHA_COLORS = ["#440154", "#3b528b", "#21918c", "#5ec962", "#e3a600"]
ALPHA_MARKERS = ["o", "s", "^", "D", "v"]


def _alpha_summary(root, name):
    """Per-config means and stds for one dataset: the run's summary CSV if it
    exists, otherwise computed from the raw per-seed CSV."""
    path = os.path.join(root, name, f"{name}_summary.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    raw_path = os.path.join(root, name, f"{name}_raw.csv")
    if not os.path.exists(raw_path):
        print(f"[skip] neither {path} nor {raw_path} found")
        return None
    raw = pd.read_csv(raw_path)
    keys = ["model"] + [c for c in ("optimizer", "kernel", "alpha_epsilon", "num_inits",
                                    "num_mc_samples", "adam_lr", "adam_epochs",
                                    "val_fraction", "val_patience", "val_check_every")
                        if c in raw.columns] + ["train_size"]
    metrics = {"loss": "final_train_nll", "accuracy": "accuracy", "ece": "ece",
               "test_mnll": "test_mnll", "train_mnll": "train_mnll",
               "train_time": "train_time"}
    rows = []
    for k, grp in raw.groupby(keys, dropna=False):
        row = dict(zip(keys, k))
        for src, dst in metrics.items():
            if src in grp.columns:
                row[f"{dst}_mean"] = grp[src].mean()
                row[f"{dst}_std"] = grp[src].std()
        row["n_seeds"] = len(grp)
        rows.append(row)
    print(f"[info] {name}: no summary CSV, computed from {raw_path}")
    return pd.DataFrame(rows)


def alpha_paper_figure(datasets):
    import importlib
    import plot_gpc_comparison as plotter
    # Fresh copy so settings from an earlier figure in the same session don't carry over
    plotter = importlib.reload(plotter)

    root = study_dir("alpha")
    out = os.path.join(root, "paper")
    os.makedirs(out, exist_ok=True)
    csvs, frames = [], []
    for name in datasets:
        df = _alpha_summary(root, name)
        if df is None:
            continue
        df = df[df["model"] == "GP+"]
        dest = os.path.join(out, f"{name}_summary.csv")
        df.to_csv(dest, index=False)
        csvs.append((dest, name))
        frames.append(df.assign(dataset=name))
    if not csvs:
        return
    summ = pd.concat(frames, ignore_index=True)
    alphas = sorted(summ["alpha_epsilon"].unique())

    rename, styles = {}, {}
    for i, a in enumerate(alphas):
        auto = "GP+ (" + plotter._format_value("alpha_epsilon", a) + ")"
        shown = rf"$\alpha_\epsilon = {a:g}$"
        rename[auto] = shown
        styles[shown] = (ALPHA_COLORS[i % len(ALPHA_COLORS)],
                         ALPHA_MARKERS[i % len(ALPHA_MARKERS)], ":")
    plotter.SUMMARY_CSVS = csvs
    plotter.PAPER_DATASETS = [n for _, n in csvs]
    plotter.PAPER_DIR = out
    plotter.WRITE_PER_DATASET = False
    plotter.PAPER_METRICS = ["train_loss", "accuracy", "ece"]
    plotter.HIDDEN_AXES = ["optimizer", "kernel", "val_fraction", "val_patience",
                           "val_check_every"]
    plotter.SHOW_ERRORBARS = True
    plotter.X_DODGE = 0.0
    plotter.KERNEL_LINESTYLES = None
    plotter.LABEL_RENAME = rename
    plotter.STYLE_OVERRIDES = styles
    plotter.LEGEND_ORDER = list(styles)
    plotter.FIGURE_NAME = "alpha_ablation"
    plotter.PANEL_PREFIX = "alpha_"
    plotter.PANEL_EXPORT = True
    plotter.PANEL_DIR = os.path.join(out, "panels")
    plotter.main()

    # ECE rank of each alpha within every (dataset, N) setting; 1 = lowest mean ECE
    summ["ece_rank"] = (summ.groupby(["dataset", "train_size"])["ece_mean"]
                            .rank(method="min"))
    summ["acc_rank"] = (summ.groupby(["dataset", "train_size"])["accuracy_mean"]
                            .rank(method="min", ascending=False))
    n_settings = summ.groupby(["dataset", "train_size"]).ngroups
    ranks = (summ.groupby("alpha_epsilon")
                 .agg(mean_ece_rank=("ece_rank", "mean"),
                      worst_ece_rank=("ece_rank", "max"),
                      times_best_ece=("ece_rank", lambda r: int((r == 1).sum())),
                      mean_acc_rank=("acc_rank", "mean"))
                 .reset_index())
    ranks.to_csv(os.path.join(out, "alpha_ece_ranks.csv"), index=False)
    lines = [
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"$\alpha_\epsilon$ & Mean ECE rank & Worst ECE rank & Lowest ECE \\",
        r"\midrule",
    ]
    for r in ranks.itertuples(index=False):
        lines.append(f"{r.alpha_epsilon:g} & {r.mean_ece_rank:.2f} & {int(r.worst_ece_rank)} "
                     f"& {r.times_best_ece}/{n_settings} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    with open(os.path.join(out, "alpha_ece_ranks.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nRanks over {n_settings} (dataset, N) settings:")
    print(ranks.to_string(index=False))
    print(f"Saved {os.path.join(out, 'alpha_ece_ranks.tex')}")


# ----------------------------------------------------------------------------
# Restart study report
# ----------------------------------------------------------------------------

def _json_list(s):
    import json
    if not isinstance(s, str):
        return None
    vals = json.loads(s)
    return [np.nan if v is None else float(v) for v in vals]


def _spearman(a, b):
    a, b = pd.Series(a), pd.Series(b)
    ok = a.notna() & b.notna()
    if ok.sum() < 3 or a[ok].nunique() < 2 or b[ok].nunique() < 2:
        return np.nan
    return a[ok].rank().corr(b[ok].rank())


# One row per fit: how the restarts compare in loss and in test metrics.
#   far_frac            share of restarts ending >FAR_RTOL above the best loss
#   sel_*               the selected (lowest-loss) restart = the reported result
#   single_*            expected result of a single random start (mean over restarts)
#   worst_*             worst restart
#   oracle_*            best restart by the test metric itself (not available in practice)
#   rho_loss_ece        Spearman correlation between restart loss and test ECE
#   rho_loss_err        Spearman correlation between restart loss and test error
def _restart_fit_table(df):
    rows = []
    for r in df.itertuples(index=False):
        loss = np.array(_json_list(r.restart_losses) or [], dtype=float)
        acc = np.array(_json_list(getattr(r, "restart_accuracy", None)) or [], dtype=float)
        ece = np.array(_json_list(getattr(r, "restart_ece", None)) or [], dtype=float)
        if len(loss) == 0 or len(acc) != len(loss):
            continue
        ok = np.isfinite(loss) & np.isfinite(acc) & np.isfinite(ece)
        if ok.sum() == 0:
            continue
        loss, acc, ece = loss[ok], acc[ok], ece[ok]
        best = loss.min()
        sel = int(np.argmin(loss))
        far = loss - best > FAR_RTOL * max(abs(best), 1.0)
        rows.append({
            "dataset": r.dataset, "kernel": r.kernel, "train_size": r.train_size,
            "seed": r.seed, "n_restarts": int(ok.sum()),
            "far_frac": far.mean(),
            "sel_acc": acc[sel], "sel_ece": ece[sel],
            "single_acc": acc.mean(), "single_ece": ece.mean(),
            "worst_acc": acc.min(), "worst_ece": ece.max(),
            "oracle_acc": acc.max(), "oracle_ece": ece.min(),
            "far_acc": acc[far].mean() if far.any() else np.nan,
            "far_ece": ece[far].mean() if far.any() else np.nan,
            "near_acc": acc[~far].mean(), "near_ece": ece[~far].mean(),
            "sel_is_best_ece": bool(ece[sel] <= ece.min() + 1e-12),
            "rho_loss_ece": _spearman(loss, ece),
            "rho_loss_err": _spearman(loss, 1 - acc),
        })
    return pd.DataFrame(rows)


def restart_report(datasets):
    raw = _load_raw("restarts", datasets)
    if raw is None:
        return
    raw = raw[raw["model"] == "GP+"]
    if "num_mc_samples" in raw and raw["num_mc_samples"].nunique() > 1:
        raw = raw[raw["num_mc_samples"] == raw["num_mc_samples"].min()]
    fits = _restart_fit_table(raw)
    if fits.empty:
        print("[restarts] no per-restart test metrics found; was this run with "
              "--study restarts?")
        return
    out = os.path.join(study_dir("restarts"), "summary")
    os.makedirs(out, exist_ok=True)
    fits.to_csv(os.path.join(out, "restart_fits.csv"), index=False)

    cols = ["far_frac", "sel_acc", "single_acc", "worst_acc", "oracle_acc",
            "sel_ece", "single_ece", "worst_ece", "oracle_ece",
            "near_acc", "far_acc", "near_ece", "far_ece",
            "sel_is_best_ece", "rho_loss_ece", "rho_loss_err"]
    by_n = (fits.groupby(["dataset", "train_size"])[cols].mean()
                .reset_index())
    by_kernel = (fits.groupby(["dataset", "kernel"])[cols].mean().reset_index())
    by_ds = fits.groupby("dataset")[cols].mean().reset_index()
    by_n.to_csv(os.path.join(out, "restart_by_size.csv"), index=False)
    by_kernel.to_csv(os.path.join(out, "restart_by_kernel.csv"), index=False)
    by_ds.to_csv(os.path.join(out, "restart_by_dataset.csv"), index=False)

    # Compact LaTeX table: one row per dataset, averaged over kernels and N
    lines = [
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r" & Worse & \multicolumn{3}{c}{Accuracy} & \multicolumn{3}{c}{ECE} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"Dataset & optima & Selected & Single start & Worst & Selected & Single start & Worst \\",
        r"\midrule",
    ]
    names = {"electrical_grid": "Electrical Grid", "truss_6d": "Truss 6D",
             "stellar": "Stellar", "steel_plates": "Steel Plates Faults"}
    for r in by_ds.itertuples(index=False):
        lines.append(f"{names.get(r.dataset, r.dataset)} & {100 * r.far_frac:.0f}\\% & "
                     f"{r.sel_acc:.3f} & {r.single_acc:.3f} & {r.worst_acc:.3f} & "
                     f"{r.sel_ece:.3f} & {r.single_ece:.3f} & {r.worst_ece:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    with open(os.path.join(out, "restart_table.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    fmt = lambda d: d.round(3).to_string(index=False)
    report = [
        "# Restart study: what does a single start cost?",
        "",
        f"{len(fits)} fits, restarts counted as worse optima if their loss is "
        f">{FAR_RTOL:.0%} above the fit's best.",
        "",
        "Selected = lowest-loss restart (the reported result); single start = mean "
        "over restarts (expected result of one random start); worst = worst restart; "
        "oracle = best restart by the test metric (not usable in practice).",
        "",
        "near/far = mean test metric of restarts within / beyond the threshold.",
        "rho = Spearman correlation across restarts within a fit (positive: higher "
        "loss goes with higher ECE / error).",
        "",
        "## By dataset (mean over kernels and N)", "", fmt(by_ds), "",
        "## By dataset and N", "", fmt(by_n), "",
        "## By dataset and kernel", "", fmt(by_kernel), "",
    ]
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    print("\n".join(report[:12]))
    print(fmt(by_ds))
    print(f"\nSaved {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", choices=("optimizer", "alpha", "restarts"), required=True)
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--kernels", nargs="*", default=None,
                        help="Override the kernels for the chosen study.")
    parser.add_argument("--adam-early-stopping", action="store_true",
                        help="Use the run scripts' validation early stopping for Adam.")
    parser.add_argument("--no-tabpfn", action="store_true",
                        help="Optimizer study: skip the TabPFN reference runs.")
    parser.add_argument("--alphas", nargs="*", type=float, default=ALPHA_VALUES)
    parser.add_argument("--alpha-optimizer", choices=("adam", "lbfgs"), default=None,
                        help="Alpha study: the optimizer picked in step 1 (required).")
    parser.add_argument("--alpha-sizes", choices=("ends", "all"), default="ends",
                        help="Alpha study: smallest and largest N only, or every N.")
    parser.add_argument("--with-tabpfn", action="store_true",
                        help="Alpha study: also run TabPFN.")
    parser.add_argument("--report-only", action="store_true",
                        help="Rebuild tables and figures from existing results.")
    parser.add_argument("--tag", default=None,
                        help="Write to ablations/<study>_<tag>/ instead of ablations/<study>/.")
    parser.add_argument("--combine", nargs="*", default=None, metavar="FOLDER",
                        help="Merge these ablations/ folders into this study's folder "
                             "(use with --tag), then rebuild the report.")
    parser.add_argument("--drop-kernels", nargs="*", default=[],
                        help="With --combine: kernels to leave out of the merge.")
    parser.add_argument("--paper-figure", action="store_true",
                        help="Build the paper figure from existing results; trains nothing. "
                             "Optimizer study: main classification figure (L-BFGS + "
                             "TabPFN). Alpha study: appendix figure and ECE rank table.")
    args = parser.parse_args()

    if args.tag:
        STUDY_FOLDER[args.study] = f"{args.study}_{args.tag}"
    if args.paper_figure:
        if args.study == "restarts":
            parser.error("--paper-figure applies to the optimizer and alpha studies.")
        if args.study == "optimizer":
            paper_figure(args.datasets)
        else:
            alpha_paper_figure(args.datasets)
        return
    if args.combine:
        if not args.tag:
            parser.error("--combine needs --tag so the merged results get their own folder.")
        combine(args.study, args.combine, args.datasets, args.drop_kernels)
        args.report_only = True

    if args.study == "alpha" and args.alpha_optimizer is None and not args.report_only:
        parser.error("--alpha-optimizer is required: run the optimizer study first "
                     "and pass the optimizer it selects.")

    if not args.report_only:
        run_study(args.study, args)
    if args.study == "optimizer":
        optimizer_report(args.datasets)
        optimizer_figures(args.datasets)
    elif args.study == "restarts":
        restart_report(args.datasets)
    else:
        alpha_report(args.datasets)


if __name__ == "__main__":
    main()
