# Functions shared by the four run scripts
# Model: Dirichlet-based GP (Milios et al)
# Shared kernel (with the exception of nugget) between classes
# Heteroscedastic noise

import copy
import itertools
import json
import os
import random
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch
from gpplus.kernels.log_scale_kernel import LogScaleKernel
from gpplus.training.callbacks import Callback
from gpplus.models.gpc import GPC
from gpplus.training.eval_classification import compute_ece, evaluate_gpc_model
from gpplus.training.optimizers import LBFGSScipy
from gpplus.training.trainer import GPTrainer
from gpplus.utils.factory import build_scaled_kernel
from gpytorch.kernels import MaternKernel

from matern_kernel import MaternHalfKernel
from validation_stop_condition import ValidationNLLStopCondition

try:
    from tabpfn import TabPFNClassifier
    TABPFN_AVAILABLE = True
    try:
        from tabpfn.constants import ModelVersion
        TABPFN_V2_AVAILABLE = True
    except ImportError:
        TABPFN_V2_AVAILABLE = False
except ImportError as _e:
    TABPFN_AVAILABLE = False
    TABPFN_V2_AVAILABLE = False
    print(f"TabPFN not available: {_e}")


def default_output_dir(name):
    """New runs go under results/classification_results/classification_new_results/<name>/."""
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from result_paths import new_results

    return os.path.join(str(new_results("classification")), name)


DTYPE = torch.float64

# Validation points excluded from train and test sets
MIN_VAL_POINTS = 10

# fixed_power=None means the PowerExp power is learned
KERNEL_CONFIGS = {
    "gaussian":   {"kind": "gaussian"},
    "matern_0.5": {"kind": "matern", "nu": 0.5},          # GPyTorch MaternKernel
    "matern_0.5_gpplus": {"kind": "matern_gpplus"},       # GP+ parameterization
    "powerexp":   {"kind": "powerexp", "fixed_power": None},
}

KERNEL_LABELS = {
    "gaussian":   "RBF ARD",
    "matern_0.5": "Matern nu=0.5 ARD",
    "matern_0.5_gpplus": "Matern nu=0.5 ARD (GP+)",
    "powerexp":   "PowerExp ARD",
}

# Same settings as experiments_regression/defaults.py (and GPTrainer's LBFGSScipy defaults)
LBFGS_DEFAULTS = {
    "max_iter": 2000,
    "max_eval": 5000,
    "tolerance_grad": 1e-5,
    "tolerance_change": 1e-9,
    "history_size": 10,
}

OPTIMIZER_NAMES = ("adam", "lbfgs")

# A restart counts as "far from best" if its final loss exceeds the best restart's
# by more than this fraction of max(|best|, 1). Raw per-restart losses are saved
# too, so the threshold can be changed afterwards.
FAR_FROM_BEST_RTOL = 0.01


# Records why L-BFGS stopped for each restart (CONVERGED, ABNORMAL_TERMINATION, ...)
class StopReasonCallback(Callback):
    def __init__(self):
        self.stop_reason = None

    def on_epoch_start(self, context):
        pass

    def on_epoch_end(self, context):
        pass

    def on_train_start(self, context):
        pass

    def on_train_end(self, context):
        self.stop_reason = context.get("lbfgs_stop_reason")

    def get_stored_parameters(self):
        return {"stop_reason": self.stop_reason}

TABPFN_MODEL_NAMES = {
    "v25": "TabPFN v2.5",
    "v2":  "TabPFN v2.0",
}

class DatasetSpec:
    def __init__(self, name, output_dir, loader, test_mode, test_size=None):
        if test_mode not in ("external", "complement", "subsample"):
            raise ValueError(f"Unknown test_mode {test_mode!r}")
        if test_mode == "subsample" and not test_size:
            raise ValueError("test_mode='subsample' requires test_size")
        self.name = name
        self.output_dir = output_dir
        self.loader = loader
        self.test_mode = test_mode
        self.test_size = test_size


def scale_inputs(x_train, x_test):
    x_train = np.asarray(x_train, dtype=np.float64)
    x_test = np.asarray(x_test, dtype=np.float64)
    mu = x_train.mean(axis=0)
    sigma = x_train.std(axis=0)
    sigma = np.where(sigma == 0, 1.0, sigma)
    return (x_train - mu) / sigma, (x_test - mu) / sigma


def collect_levels(X, cat_cols):
    levels = []
    for col_group in cat_cols:
        if len(col_group) > 1:
            levels.append(None)
        else:
            levels.append(sorted(np.unique(X[:, col_group[0]].astype(int))))
    return levels


def onehot_encode(X, cat_cols, cont_cols, levels=None):
    parts = [X[:, cont_cols]]
    for g, col_group in enumerate(cat_cols):
        if len(col_group) > 1:
            parts.append(X[:, col_group].astype(np.float64))
            continue
        col = X[:, col_group[0]].astype(int)
        unique_vals = sorted(np.unique(col)) if levels is None else levels[g]
        for v in unique_vals:
            parts.append((col == v).astype(np.float64).reshape(-1, 1))
    return np.hstack(parts)


def _allocate_stratified_counts(class_counts, n_total):
    proportions = class_counts / class_counts.sum()
    raw = proportions * n_total
    base = np.floor(raw).astype(int)
    for i, count in enumerate(class_counts):
        if base[i] == 0 and count > 0:
            base[i] = 1
    deficit = int(n_total - base.sum())
    if deficit > 0:
        order = np.argsort(-(raw - base))
        for idx in order[:deficit]:
            base[idx] += 1
    elif deficit < 0:
        for idx in np.argsort(-base):
            if deficit == 0:
                break
            remove = min(-deficit, base[idx] - 1)
            base[idx] -= remove
            deficit += remove
    for i, count in enumerate(class_counts):
        if base[i] > count:
            overflow = base[i] - count
            base[i] = count
            for j in np.argsort(-(class_counts - base)):
                if j == i or overflow == 0:
                    continue
                take = min(overflow, class_counts[j] - base[j])
                base[j] += take
                overflow -= take
    return base


def validation_reserve(train_sizes, val_fraction):
    if val_fraction <= 0:
        return 0
    return max(MIN_VAL_POINTS, round(max(train_sizes) * val_fraction))


def train_universe_size(train_sizes, val_fraction):
    return max(train_sizes) + validation_reserve(train_sizes, val_fraction)


def stratified_nested_train_pools(y, train_sizes, max_train_size, seed):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    classes = np.unique(y)
    class_order = {}
    for c in classes:
        idx_c = np.where(y == c)[0]
        class_order[c] = idx_c[rng.permutation(len(idx_c))]
    class_counts = np.array([len(class_order[c]) for c in classes], dtype=np.int64)
    pools = {}
    for ts in sorted(set(list(train_sizes) + [max_train_size])):
        counts = _allocate_stratified_counts(class_counts, ts)
        picked = [class_order[c][:counts[ci]] for ci, c in enumerate(classes)]
        pools[ts] = np.concatenate(picked)
    return pools


def stratified_test_sample(y, candidate_idx, n_test, seed):
    rng = np.random.default_rng(seed + 99999)
    y_cand = y[candidate_idx]
    classes = np.unique(y_cand)
    counts = np.array([np.sum(y_cand == c) for c in classes], dtype=np.int64)
    n_test = min(n_test, len(candidate_idx))
    alloc = _allocate_stratified_counts(counts, n_test)
    selected = []
    for c, n_take in zip(classes, alloc, strict=True):
        idx_c = candidate_idx[np.where(y_cand == c)[0]]
        chosen = idx_c[rng.choice(len(idx_c), size=int(n_take), replace=False)]
        selected.append(chosen)
    return np.concatenate(selected)


def make_validation_split(idx_train, idx_universe, n, val_fraction, seed, dataset_name=""):
    if val_fraction <= 0:
        return None

    n_val = max(MIN_VAL_POINTS, round(n * val_fraction))
    rng = np.random.default_rng(seed + 77777)
    available = np.setdiff1d(idx_universe, idx_train, assume_unique=False)
    if len(available) < n_val:
        print(f"[warn] {dataset_name} n={n}: reserve has {len(available)} point(s), "
              f"need {n_val} for validation — early stopping disabled for this config.",
              flush=True)
        return None
    return rng.choice(available, size=n_val, replace=False)


# Unbatched (batch_shape=()): one hyperparameter set shared across classes
# Sharing ties parameter values only
# Latent processes stay independent a priori
def build_kernel(kernel_label, input_dim):
    if kernel_label not in KERNEL_CONFIGS:
        raise ValueError(f"Unknown kernel {kernel_label!r}. "
                         f"Expected one of {list(KERNEL_CONFIGS)}.")
    cfg = KERNEL_CONFIGS[kernel_label]
    batch_shape = torch.Size()

    if cfg["kind"] == "matern_gpplus":
        return LogScaleKernel(
            MaternHalfKernel(batch_shape=batch_shape, ard_num_dims=input_dim),
            batch_shape=batch_shape,
        )
    if cfg["kind"] == "matern":
        return LogScaleKernel(
            MaternKernel(nu=cfg["nu"], batch_shape=batch_shape, ard_num_dims=input_dim),
            batch_shape=batch_shape,
        )
    return build_scaled_kernel(
        kind=cfg["kind"],
        batch_shape=batch_shape,
        ard_num_dims=input_dim,
        fixed_power=cfg.get("fixed_power"),
    )


def build_model(train_x, train_y, kernel_label, input_dim, alpha_epsilon):
    covar_module = build_kernel(kernel_label, input_dim)
    return GPC(train_x=train_x, train_y=train_y,
               covar_module=covar_module, alpha_epsilon=alpha_epsilon)


def run_gp(X_train_pool, y_train_pool, X_test, y_test, input_dim,
           idx_train, idx_val, seed, kernel, alpha_epsilon, num_inits,
           optimizer, early_stopping, mc_sample_values, restart_metrics=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    X_tr_raw = X_train_pool[idx_train]
    y_tr = y_train_pool[idx_train]
    X_tr, X_te = scale_inputs(X_tr_raw, X_test)

    train_x = torch.tensor(X_tr, dtype=DTYPE)
    train_y = torch.tensor(y_tr, dtype=torch.long)
    test_x = torch.tensor(X_te, dtype=DTYPE)
    test_y = torch.tensor(y_test, dtype=torch.long)

    model = build_model(train_x, train_y, kernel, input_dim, alpha_epsilon)

    trainer_kwargs = {
        "model": model,
        "num_inits": num_inits,
        "seed": seed,
        "stop_conditions": [],
    }
    if optimizer["name"] == "adam":
        trainer_kwargs.update(optimizer_class=torch.optim.Adam,
                              optimizer_kwargs={"lr": optimizer["lr"]},
                              num_epochs=optimizer["num_epochs"])
    else:
        # GPTrainer runs one outer step for L-BFGS; the inner iterations are
        # limited by max_iter / max_eval and the tolerances.
        trainer_kwargs.update(optimizer_class=LBFGSScipy,
                              optimizer_kwargs=_lbfgs_kwargs(optimizer),
                              num_epochs=1,
                              callbacks=[StopReasonCallback()])

    # Early stopping is checked once per outer epoch, so it only applies to Adam.
    if optimizer["name"] == "adam" and idx_val is not None and early_stopping is not None:
        _, X_val = scale_inputs(X_tr_raw, X_train_pool[idx_val])
        trainer_kwargs["stop_conditions"] = [ValidationNLLStopCondition(
            val_x=torch.tensor(X_val, dtype=DTYPE),
            val_y=torch.tensor(y_train_pool[idx_val], dtype=torch.long),
            patience=early_stopping["patience"],
            check_every=early_stopping["check_every"],
        )]

    t0 = time.perf_counter()
    trainer = GPTrainer(**trainer_kwargs)
    results = trainer.train()
    train_time = time.perf_counter() - t0

    restarts = _restart_summary(results)
    loss = restarts["best_loss"]

    stopped_epoch = None
    for sc in trainer_kwargs["stop_conditions"]:
        if getattr(sc, "stopped_epoch", None) is not None:
            stopped_epoch = sc.stopped_epoch

    scores = {}
    for n_mc in mc_sample_values:
        out = evaluate_gpc_model(model, test_x, test_y, num_mc_samples=n_mc)
        out_tr = evaluate_gpc_model(model, train_x, train_y, num_mc_samples=n_mc)
        scores[n_mc] = {
            "accuracy": float(out.get("accuracy", float("nan"))),
            "ece": float(out.get("ece", float("nan"))),
            "test_mnll": _mnll(out.get("probs"), test_y),
            "train_accuracy": float(out_tr.get("accuracy", float("nan"))),
            "train_mnll": _mnll(out_tr.get("probs"), train_y),
        }

    # Test metrics of every restart, not just the selected one. Done after the
    # main scores so those are computed exactly as in runs without this option.
    if restart_metrics:
        restarts.update(_restart_test_metrics(model, results, test_x, test_y,
                                              mc_sample_values[0], seed))

    return {"loss": float(loss), "train_time": train_time,
            "stopped_epoch": stopped_epoch, "scores": scores,
            "pe_power": _pe_power(model), **restarts}


# Load each restart's final hyperparameters in turn and score it on the test set.
# Lists line up with restart_losses (None for failed restarts). The selected
# (lowest-loss) state is restored afterwards.
def _restart_test_metrics(model, results, test_x, test_y, n_mc, seed):
    best_state = copy.deepcopy(model.state_dict())
    acc, ece, mnll = [], [], []
    for r in results:
        value = r.get("loss")
        state = r.get("state_dict")
        if r.get("error") or state is None or value is None or not np.isfinite(value):
            acc.append(None)
            ece.append(None)
            mnll.append(None)
            continue
        model.train()
        model.load_state_dict(state)
        torch.manual_seed(seed)
        out = evaluate_gpc_model(model, test_x, test_y, num_mc_samples=n_mc)
        acc.append(float(out.get("accuracy", float("nan"))))
        ece.append(float(out.get("ece", float("nan"))))
        mnll.append(_mnll(out.get("probs"), test_y))
    model.train()
    model.load_state_dict(best_state)
    model.eval()
    return {"restart_accuracy": json.dumps(acc), "restart_ece": json.dumps(ece),
            "restart_test_mnll": json.dumps(mnll)}


# Mean negative log predictive probability of the true class
def _mnll(probs, y):
    if probs is None:
        return float("nan")
    probs = torch.as_tensor(probs, dtype=torch.float64)
    y = torch.as_tensor(y, dtype=torch.long)
    p = probs[torch.arange(len(y)), y].clamp_min(1e-12)
    return float(-torch.log(p).mean())


# Learned PowerExp power (nan for other kernels)
def _pe_power(model):
    power = float("nan")
    for module in model.covar_module.modules():
        if hasattr(module, "raw_power"):
            power = float(module.power.detach().mean())
    return power


# Per-restart bookkeeping: failures, spread, and L-BFGS stop reasons
def _restart_summary(results):
    losses, n_failed, reasons = [], 0, []
    for r in results:
        value = r.get("loss")
        if r.get("error") or value is None or not np.isfinite(value):
            n_failed += 1
            losses.append(None)
            continue
        losses.append(float(value))
        reason = ((r.get("callback_data") or {})
                  .get("StopReasonCallback", {}).get("stop_reason"))
        if reason:
            reasons.append(str(reason))
    valid = [v for v in losses if v is not None]
    if not valid:
        raise RuntimeError("every initialization failed")
    best = min(valid)
    tol = FAR_FROM_BEST_RTOL * max(abs(best), 1.0)
    return {
        "best_loss": best,
        "restart_losses": json.dumps(losses),
        "n_inits_failed": n_failed,
        "n_inits_far_from_best": sum(v - best > tol for v in valid),
        "restart_loss_spread": max(valid) - best,
        "n_lbfgs_abnormal": sum("ABNORMAL" in r.upper() for r in reasons),
        "lbfgs_stop_reasons": json.dumps(sorted(set(reasons))),
    }


def run_tabpfn(X_train_pool, y_train_pool, X_test, y_test, idx_train,
               version_key, seed):
    random.seed(seed)
    np.random.seed(seed)

    X_tr, X_te = scale_inputs(X_train_pool[idx_train], X_test)
    y_tr = y_train_pool[idx_train]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if version_key == "v25":
        clf = TabPFNClassifier(device=device)
    else:
        clf = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device=device)

    t0 = time.perf_counter()
    clf.fit(X_tr, y_tr)
    probs = clf.predict_proba(X_te)
    train_time = time.perf_counter() - t0

    test_mnll = _mnll(probs, y_test)
    accuracy = float((probs.argmax(axis=1) == y_test).mean())
    ece = compute_ece(torch.tensor(probs, dtype=torch.float32),
                      torch.tensor(y_test, dtype=torch.long), n_bins=10)
    return {"accuracy": accuracy, "ece": float(ece), "test_mnll": test_mnll,
            "train_time": train_time}


RESTART_COLUMNS = ["restart_losses", "n_inits_failed", "n_inits_far_from_best",
                   "restart_loss_spread", "n_lbfgs_abnormal", "lbfgs_stop_reasons"]
# Written only when the sweep sets "restart_metrics": True
RESTART_TEST_COLUMNS = ["restart_accuracy", "restart_ece", "restart_test_mnll"]

CONFIG_COLUMNS = [
    "optimizer", "kernel", "alpha_epsilon", "num_inits", "num_mc_samples",
    "adam_lr", "adam_epochs", "val_fraction", "val_patience", "val_check_every",
]


def _validate_sweep(sweep):
    required = {"kernels", "alpha_epsilon", "train_sizes", "seeds", "num_inits",
                "num_mc_samples", "early_stopping", "run_tabpfn"}
    missing = required - set(sweep)
    if missing:
        raise ValueError(f"SWEEP is missing {sorted(missing)}")
    if "adam" not in sweep and "optimizers" not in sweep:
        raise ValueError("SWEEP needs 'adam' or 'optimizers'")
    for key in required - {"run_tabpfn"}:
        if not isinstance(sweep[key], (list, tuple)) or len(sweep[key]) == 0:
            raise ValueError(f"SWEEP['{key}'] must be a non-empty list")
    for opt in _optimizers(sweep):
        if opt["name"] not in OPTIMIZER_NAMES:
            raise ValueError(f"unknown optimizer {opt['name']!r}; expected one of {OPTIMIZER_NAMES}")
        if opt["name"] == "adam" and not {"lr", "num_epochs"} <= set(opt):
            raise ValueError("each Adam entry needs 'lr' and 'num_epochs'")
    for es in sweep["early_stopping"]:
        if es is None:
            continue
        if not {"val_fraction", "patience", "check_every"} <= set(es):
            raise ValueError("each SWEEP['early_stopping'] entry needs "
                             "'val_fraction', 'patience' and 'check_every', "
                             "or must be None to disable it")


def _lbfgs_kwargs(opt):
    return {k: opt.get(k, v) for k, v in LBFGS_DEFAULTS.items()}


# SWEEP["optimizers"] takes dicts such as {"name": "adam", "lr": 0.01, "num_epochs": 2000}
# or {"name": "lbfgs"} (LBFGS_DEFAULTS, any key overridable).
# Without it, the SWEEP["adam"] entries are used, as in the original run scripts.
def _optimizers(sweep):
    if "optimizers" in sweep:
        return [dict(o) for o in sweep["optimizers"]]
    return [{"name": "adam", **a} for a in sweep["adam"]]


def _fit_configs(sweep):
    configs = []
    for k, a, ni, opt, es in itertools.product(
            sweep["kernels"], sweep["alpha_epsilon"], sweep["num_inits"],
            _optimizers(sweep), sweep["early_stopping"]):
        if opt["name"] != "adam":
            es = None  # not used by L-BFGS
        cfg = {"kernel": k, "alpha_epsilon": a, "num_inits": ni,
               "optimizer": opt, "early_stopping": es}
        if cfg not in configs:
            configs.append(cfg)
    return configs


def _config_row(fit_cfg, n_mc):
    es = fit_cfg["early_stopping"] or {}
    opt = fit_cfg["optimizer"]
    is_adam = opt["name"] == "adam"
    return {
        "optimizer": opt["name"],
        "kernel": fit_cfg["kernel"],
        "alpha_epsilon": fit_cfg["alpha_epsilon"],
        "num_inits": fit_cfg["num_inits"],
        "num_mc_samples": n_mc,
        "adam_lr": opt["lr"] if is_adam else float("nan"),
        "adam_epochs": opt["num_epochs"] if is_adam else float("nan"),
        "val_fraction": es.get("val_fraction", 0.0),
        "val_patience": es.get("patience", float("nan")),
        "val_check_every": es.get("check_every", float("nan")),
    }


def _seed_data(spec, seed, loaded, train_sizes, val_fraction):
    universe = train_universe_size(train_sizes, val_fraction)

    if spec.test_mode == "external":
        X_pool, y_pool, X_test, y_test = loaded
        pools = stratified_nested_train_pools(y_pool, train_sizes, universe, seed)
        return X_pool, y_pool, X_test, y_test, pools

    X, y = loaded
    pools = stratified_nested_train_pools(y, train_sizes, universe, seed)
    mask = np.ones(len(y), dtype=bool)
    mask[pools[universe]] = False
    idx_cand = np.where(mask)[0]
    if spec.test_mode == "subsample":
        idx_cand = stratified_test_sample(y, idx_cand, spec.test_size, seed)
    print(f"  Test size: {len(idx_cand)}, counts: {np.bincount(y[idx_cand])}")
    return X, y, X[idx_cand], y[idx_cand], pools


# Optional columns: TabPFN rows and older raw files leave them empty
def _mean_std(grp, col):
    if col not in grp:
        return {f"{col}_mean": float("nan"), f"{col}_std": float("nan")}
    return {f"{col}_mean": grp[col].mean(), f"{col}_std": grp[col].std()}


def _total(grp, col):
    return grp[col].sum(min_count=1) if col in grp else float("nan")


# Write the results CSV and seed-aggregated summary
def save_results(rows, dataset_name, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(rows)

    raw_path = os.path.join(output_dir, f"{dataset_name}_raw.csv")
    df.to_csv(raw_path, index=False)
    print(f"\nRaw results saved to {raw_path}")

    group_cols = ["model"] + CONFIG_COLUMNS + ["train_size"]
    present = [c for c in group_cols if c in df.columns]
    summary = []
    for keys, grp in df.groupby(present, dropna=False):
        row = dict(zip(present, keys if isinstance(keys, tuple) else (keys,),
                       strict=True))
        row.update({
            "final_train_nll_mean": grp["loss"].mean(),
            "final_train_nll_std": grp["loss"].std(),
            "accuracy_mean": grp["accuracy"].mean(),
            "accuracy_std": grp["accuracy"].std(),
            "ece_mean": grp["ece"].mean(),
            "ece_std": grp["ece"].std(),
            **_mean_std(grp, "test_mnll"),
            **_mean_std(grp, "train_mnll"),
            **_mean_std(grp, "train_accuracy"),
            **_mean_std(grp, "restart_loss_spread"),
            **_mean_std(grp, "pe_power"),
            "n_inits_failed_total": _total(grp, "n_inits_failed"),
            "n_inits_far_from_best_total": _total(grp, "n_inits_far_from_best"),
            "n_lbfgs_abnormal_total": _total(grp, "n_lbfgs_abnormal"),
            "train_time_mean": grp["train_time"].mean(),
            "train_time_std": grp["train_time"].std(),
            "stopped_epoch_mean": grp["stopped_epoch"].dropna().mean(),
            "n_seeds": int(grp["seed"].nunique()),
        })
        summary.append(row)

    df_summary = pd.DataFrame(summary).sort_values(present)
    summary_path = os.path.join(output_dir, f"{dataset_name}_summary.csv")
    df_summary.to_csv(summary_path, index=False)
    print(f"Summary saved to {summary_path}")
    return raw_path, summary_path


def run_sweep(spec, sweep, loader_cfg=None):
    _validate_sweep(sweep)

    train_sizes = sorted(sweep["train_sizes"])
    fit_configs = _fit_configs(sweep)
    mc_values = sorted(sweep["num_mc_samples"])
    n_runs = (len(fit_configs) * len(train_sizes) * len(sweep["seeds"]))

    print(f"\n{'=' * 70}\nDataset: {spec.name}  (output_dir={spec.output_dir})")
    print(f"{len(fit_configs)} fit config(s) x {len(train_sizes)} train size(s) "
          f"x {len(sweep['seeds'])} seed(s) = {n_runs} fits")
    print(f"{'=' * 70}")

    loaded = spec.loader(loader_cfg or {})
    input_dim = loaded[0].shape[1]

    max_val_fraction = max(
        (es or {}).get("val_fraction", 0.0) for es in sweep["early_stopping"])
    # Keep the validation reserve out of train and test even when no config uses
    # early stopping, so the test set matches runs that did use it.
    max_val_fraction = max(max_val_fraction, sweep.get("reserve_val_fraction", 0.0))

    rows = []
    for seed in sweep["seeds"]:
        print(f"\n=== Seed {seed} ===")
        X_pool, y_pool, X_test, y_test, pools = _seed_data(
            spec, seed, loaded, train_sizes, max_val_fraction)
        idx_universe = pools[train_universe_size(train_sizes, max_val_fraction)]
        tabpfn_cache = {}

        for n in train_sizes:
            idx_train = pools[n]

            for fit_cfg in fit_configs:
                es = fit_cfg["early_stopping"]
                val_fraction = (es or {}).get("val_fraction", 0.0)
                idx_val = make_validation_split(
                    idx_train, idx_universe, n, val_fraction, seed,
                    dataset_name=spec.name)

                desc = (f"  N={n:4d}  opt={fit_cfg['optimizer']['name']}  "
                        f"kernel={fit_cfg['kernel']}  "
                        f"alpha={fit_cfg['alpha_epsilon']}  "
                        f"inits={fit_cfg['num_inits']}  seed={seed}")
                print(desc, end=" ... ", flush=True)

                try:
                    out = run_gp(
                        X_pool, y_pool, X_test, y_test, input_dim,
                        idx_train, idx_val, seed,
                        kernel=fit_cfg["kernel"],
                        alpha_epsilon=fit_cfg["alpha_epsilon"],
                        num_inits=fit_cfg["num_inits"],
                        optimizer=fit_cfg["optimizer"],
                        early_stopping=es,
                        mc_sample_values=mc_values,
                        restart_metrics=sweep.get("restart_metrics", False),
                    )
                    stop_str = (f"  stopped@{out['stopped_epoch']}"
                                if out["stopped_epoch"] else "")
                    head = out["scores"][mc_values[0]]
                    print(f"loss={out['loss']:.4f}  acc={head['accuracy']:.4f}  "
                          f"ece={head['ece']:.4f}  t={out['train_time']:.1f}s{stop_str}")
                    for n_mc in mc_values:
                        rows.append({
                            "model": "GP+",
                            **_config_row(fit_cfg, n_mc),
                            "seed": seed, "train_size": n,
                            "loss": out["loss"],
                            **out["scores"][n_mc],
                            "train_time": out["train_time"],
                            "stopped_epoch": out["stopped_epoch"],
                            "pe_power": out["pe_power"],
                            **{k: out[k] for k in RESTART_COLUMNS},
                            **{k: out[k] for k in RESTART_TEST_COLUMNS if k in out},
                        })
                # A failed config must not end the sweep.
                except Exception as e:  # noqa: BLE001  # pylint: disable=broad-exception-caught
                    print(f"FAILED: {e}")
                    traceback.print_exc()
                    for n_mc in mc_values:
                        rows.append({
                            "model": "GP+",
                            **_config_row(fit_cfg, n_mc),
                            "seed": seed, "train_size": n,
                            "loss": float("nan"), "accuracy": float("nan"),
                            "ece": float("nan"), "train_time": float("nan"),
                            "stopped_epoch": None,
                            "n_inits_failed": fit_cfg["num_inits"],
                        })

            if sweep["run_tabpfn"] and TABPFN_AVAILABLE:
                for vkey, model_name in TABPFN_MODEL_NAMES.items():
                    if vkey == "v2" and not TABPFN_V2_AVAILABLE:
                        continue
                    if (n, vkey) not in tabpfn_cache:
                        print(f"  N={n:4d}  {model_name}  seed={seed}",
                              end=" ... ", flush=True)
                        try:
                            res = run_tabpfn(X_pool, y_pool, X_test, y_test,
                                             idx_train, vkey, seed)
                            print(f"acc={res['accuracy']:.4f}  ece={res['ece']:.4f}  "
                                  f"t={res['train_time']:.1f}s")
                        # A failed baseline must not end the sweep.
                        except Exception as e:  # noqa: BLE001  # pylint: disable=broad-exception-caught
                            res = {"accuracy": float("nan"), "ece": float("nan"),
                                   "test_mnll": float("nan"), "train_time": float("nan")}
                            print(f"FAILED: {e}")
                            traceback.print_exc()
                        tabpfn_cache[(n, vkey)] = res
                    res = tabpfn_cache[(n, vkey)]
                    rows.append({
                        "model": model_name,
                        **dict.fromkeys(CONFIG_COLUMNS),
                        "seed": seed, "train_size": n,
                        "loss": float("nan"),
                        "accuracy": res["accuracy"], "ece": res["ece"],
                        "test_mnll": res["test_mnll"],
                        "train_time": res["train_time"], "stopped_epoch": None,
                    })

    return save_results(rows, spec.name, spec.output_dir)
