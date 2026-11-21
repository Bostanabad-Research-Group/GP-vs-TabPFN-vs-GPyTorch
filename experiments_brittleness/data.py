"""Problem data for the brittleness grid (wraps experiments_regression loaders)."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import torch

import defaults

_HERE = Path(__file__).resolve().parent
_REG = _HERE.parent / "experiments_regression"
if str(_REG) not in sys.path:
    sys.path.append(str(_REG))

from gpplus.utils.onehot_encode_data import encode_qual_data, learn_encodings  # noqa: E402
from load_experimental_data import (  # noqa: E402
    generate_griewank_data,
    generate_mf_buckling_data_with_folds,
    generate_mf_wing_data,
    generate_tabpfn_1d_chirp_data,
    generate_tabpfn_1d_damped_sine_data,
    generate_tabpfn_1d_discontinuity_data,
    generate_tabpfn_1d_localized_bump_data,
    generate_tabpfn_1d_triangle_wave_data,
)

# Paper Fig. 1 toys (same generators as experiments_regression/A22_regression_1D.py)
ONEDIM_GENERATORS = {
    "discontinuity": generate_tabpfn_1d_discontinuity_data,
    "triangle_wave": generate_tabpfn_1d_triangle_wave_data,
    "chirp": generate_tabpfn_1d_chirp_data,
    "localized_bump": generate_tabpfn_1d_localized_bump_data,
    "damped_sine": generate_tabpfn_1d_damped_sine_data,
}
ONEDIM_BOUNDS = {
    "discontinuity": [-0.5, 0.5],
    "triangle_wave": [-0.5, 0.5],
    "chirp": [-0.5, 0.5],
    "localized_bump": [-0.5, 0.5],
    "damped_sine": [-0.5, 0.5],
}


@dataclass
class FoldData:
    X_train: torch.Tensor
    y_train: torch.Tensor
    X_test: torch.Tensor
    y_test: torch.Tensor
    y_train_mean: torch.Tensor | None
    y_train_std: torch.Tensor | None


def _standardize(
    X_train: torch.Tensor,
    X_test: torch.Tensor,
    y_train: torch.Tensor,
    y_test: torch.Tensor,
) -> FoldData:
    import gpplus

    dtype = defaults.DTYPE_GP or defaults.get_dtype_gp()
    X_train = X_train.detach().clone().to(dtype=dtype)
    X_test = X_test.detach().clone().to(dtype=dtype)
    y_train = y_train.detach().clone().to(dtype=dtype)
    y_test = y_test.detach().clone().to(dtype=dtype)

    if defaults.STANDARDIZE_X:
        if defaults.X_STANDARDIZE_METHOD == 0:
            Xscaler = gpplus.utils.StandardScaler()
        elif defaults.X_STANDARDIZE_METHOD == 1:
            Xscaler = gpplus.utils.UniformScaler(scale_to_neg_one=False)
        else:
            Xscaler = gpplus.utils.UniformScaler(scale_to_neg_one=True)
        Xscaler.fit(X_train)
        X_train = Xscaler.transform(X_train)
        X_test = Xscaler.transform(X_test)

    y_mean = y_std = None
    if defaults.STANDARDIZE_Y:
        Yscaler = gpplus.utils.StandardScaler()
        Yscaler.fit(y_train)
        y_mean, y_std = Yscaler.mean, Yscaler.std
        y_train = Yscaler.transform(y_train)

    return FoldData(X_train, y_train, X_test, y_test, y_mean, y_std)


def load_fold(
    problem: str,
    dimensions: int,
    train_size: int,
    noise: float,
    seed_index: int,
    num_test: int | None = None,
) -> FoldData:
    """Build one train fold + shared test set (matched to regression scripts)."""
    from gpplus.utils import set_seed

    num_test = int(num_test or defaults.NUM_TEST)
    seed = defaults.SEED
    set_seed(seed)

    train_per_run = int(train_size * dimensions)
    num_runs_gen = max(defaults.NUM_SEEDS, 20)
    n_train_pool = num_runs_gen * train_per_run

    if problem == "wing":
        X_train_all, y_train_all, X_test_all, y_test_all = generate_mf_wing_data(
            train_samples_per_source=[n_train_pool, 0, 0, 0],
            test_samples_per_source=[num_test, 0, 0, 0],
            train_noise=noise,
            test_noise=noise,
            noise_type=defaults.NOISE_TYPE,
            seed=seed,
        )
        if X_train_all.shape[1] == 11:
            X_train_all = X_train_all[:, :10]
        if X_test_all.shape[1] == 11:
            X_test_all = X_test_all[:, :10]
        all_indices = torch.randperm(n_train_pool)
        train_indices_2d = all_indices.reshape(num_runs_gen, train_per_run)
        idx = train_indices_2d[seed_index]
        return _standardize(
            X_train_all[idx], X_test_all, y_train_all[idx], y_test_all
        )

    if problem == "buckling":
        # Match A2_buckling_SF_GPvsPFN: 2-source list, SF uses s0 only; encode cats.
        X_train_runs, y_train_runs, X_test_all, y_test_all = generate_mf_buckling_data_with_folds(
            train_samples_per_source=[n_train_pool, 0],
            test_samples_per_source=[num_test, 0],
            num_runs=num_runs_gen,
            train_noise=[noise, 0.0],
            test_noise=[noise, 0.0],
            noise_type=defaults.NOISE_TYPE,
            seed=seed,
        )
        for i in range(len(X_train_runs)):
            if X_train_runs[i].shape[1] == 5:
                X_train_runs[i] = X_train_runs[i][:, :4]
        if X_test_all.shape[1] == 5:
            X_test_all = X_test_all[:, :4]

        X_all = torch.cat([X_test_all, torch.cat(X_train_runs, dim=0)], dim=0)
        qual_dict = learn_encodings(X_all)
        X_test_enc, _, _, _ = encode_qual_data(X_test_all, qual_dict=qual_dict, source_col=None)
        X_tr_enc, _, _, _ = encode_qual_data(
            X_train_runs[seed_index], qual_dict=qual_dict, source_col=None
        )
        return _standardize(
            X_tr_enc, X_test_enc, y_train_runs[seed_index], y_test_all
        )

    if problem == "griewank":
        X_train_all, y_train_all, X_test_all, y_test_all = generate_griewank_data(
            n_train=n_train_pool,
            n_test=num_test,
            dimensions=dimensions,
            x_bounds=[-600, 600],
            train_noise=noise,
            test_noise=noise,
            noise_type=defaults.NOISE_TYPE,
            seed=seed,
        )
        all_indices = torch.randperm(n_train_pool)
        train_indices_2d = all_indices.reshape(num_runs_gen, train_per_run)
        idx = train_indices_2d[seed_index]
        return _standardize(
            X_train_all[idx], X_test_all, y_train_all[idx], y_test_all
        )

    if problem in ONEDIM_GENERATORS:
        # Fig. 1 toys: N = train_size * dimensions with dimensions=1 → N=train_size.
        gen = ONEDIM_GENERATORS[problem]
        bounds = ONEDIM_BOUNDS[problem]
        X_train_all, y_train_all, X_test_all, y_test_all = gen(
            n_train=n_train_pool,
            n_test=num_test,
            x_bounds=bounds,
            train_noise=noise,
            test_noise=noise,
            noise_type=defaults.NOISE_TYPE,
            seed=seed,
        )
        all_indices = torch.randperm(n_train_pool)
        train_indices_2d = all_indices.reshape(num_runs_gen, train_per_run)
        idx = train_indices_2d[seed_index]
        return _standardize(
            X_train_all[idx], X_test_all, y_train_all[idx], y_test_all
        )

    raise ValueError(f"Unknown problem {problem!r}")
