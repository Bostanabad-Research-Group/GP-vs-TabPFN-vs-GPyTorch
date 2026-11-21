"""Build ExactGP / GP+ models for each ablation config (add-from-GPyTorch)."""

from __future__ import annotations

import gpytorch
import torch
from gpytorch.constraints import Interval, Positive

import gpplus
from gpplus.constraints import SoftClamp
from gpplus.kernels import GaussianKernel, LogScaleKernel
from gpplus.likelihoods import LogGaussianLikelihood

import defaults
from configs import AblationConfig
from constraints_util import replace_softclamp_with_interval


class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, mean_module, covar_module):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = mean_module
        self.covar_module = covar_module

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )


def _softclamp(bounds: tuple[float, float]) -> SoftClamp:
    return SoftClamp(
        lower_bound=bounds[0],
        upper_bound=bounds[1],
        margin=defaults.SOFTCLAMP_MARGIN,
    )


def _interval(bounds: tuple[float, float]) -> Interval:
    return Interval(bounds[0], bounds[1])


def build_model(cfg: AblationConfig, X_train: torch.Tensor, y_train: torch.Tensor):
    """Return a ready-to-train model for ``cfg`` (constraints applied)."""
    input_dim = int(X_train.shape[-1])
    dtype = defaults.DTYPE_GP or defaults.get_dtype_gp()

    if cfg.stack == "gpytorch":
        # G0 / G1 / legacy A — real GPyTorch baseline shell.
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        mean = gpytorch.means.ConstantMean()
        covar = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=input_dim)
        )
        model = ExactGPModel(X_train, y_train, likelihood, mean, covar)
        return model.to(dtype=dtype)

    # GP+ / log path (L, LS, LSI, P, F, legacy B/D/E, and legacy C non-log)
    if cfg.use_log_scale:
        if cfg.constraint_style == "softclamp":
            length_c = _softclamp(defaults.SOFTCLAMP_LENGTHSCALE)
            out_c = _softclamp(defaults.SOFTCLAMP_OUTPUTSCALE)
            noise_c = _softclamp(defaults.SOFTCLAMP_NOISE)
        elif cfg.constraint_style == "interval":
            length_c = _interval(defaults.SOFTCLAMP_LENGTHSCALE)
            out_c = _interval(defaults.SOFTCLAMP_OUTPUTSCALE)
            noise_c = _interval(defaults.SOFTCLAMP_NOISE)
        else:
            # Unexpected on log path — fall back to Positive (library-like).
            length_c = Positive()
            out_c = Positive()
            noise_c = Positive()

        base = GaussianKernel(
            ard_num_dims=input_dim,
            lengthscale_constraint=length_c,
        )
        kernel = LogScaleKernel(base, outputscale_constraint=out_c)
        likelihood = LogGaussianLikelihood(noise_constraint=noise_c)
        model = gpplus.models.GPR(
            X_train, y_train, likelihood=likelihood, kernel_module=kernel
        )
        if cfg.constraint_style == "interval":
            replace_softclamp_with_interval(model)
        return model.to(dtype=dtype)

    # Non-log GP+ shell (legacy C only). SoftClamp bounds are for log10 raw space —
    # this path is kept for old result replay; do not use in the primary add-from-G ladder.
    length_c = (
        _softclamp(defaults.SOFTCLAMP_LENGTHSCALE)
        if cfg.constraint_style == "softclamp"
        else _interval(defaults.SOFTCLAMP_LENGTHSCALE)
    )
    out_c = (
        _softclamp(defaults.SOFTCLAMP_OUTPUTSCALE)
        if cfg.constraint_style == "softclamp"
        else _interval(defaults.SOFTCLAMP_OUTPUTSCALE)
    )
    noise_c = (
        _softclamp(defaults.SOFTCLAMP_NOISE)
        if cfg.constraint_style == "softclamp"
        else _interval(defaults.SOFTCLAMP_NOISE)
    )
    covar = gpytorch.kernels.ScaleKernel(
        gpytorch.kernels.RBFKernel(
            ard_num_dims=input_dim,
            lengthscale_constraint=length_c,
        ),
        outputscale_constraint=out_c,
    )
    likelihood = gpytorch.likelihoods.GaussianLikelihood(noise_constraint=noise_c)
    mean = gpytorch.means.ConstantMean()
    model = gpplus.models.GPR(
        X_train,
        y_train,
        likelihood=likelihood,
        mean_module=mean,
        kernel_module=covar,
    )
    return model.to(dtype=dtype)
