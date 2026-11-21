"""Build ExactGP / GP+ models for each ablation config."""

from __future__ import annotations

import gpytorch
import torch
from gpytorch.constraints import Interval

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

    if cfg.stack == "gpytorch":
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        mean = gpytorch.means.ConstantMean()
        covar = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=input_dim)
        )
        model = ExactGPModel(X_train, y_train, likelihood, mean, covar)
        dtype = defaults.DTYPE_GP or defaults.get_dtype_gp()
        return model.to(dtype=dtype)

    # GP+ path (B/C/D/E/F)
    if cfg.use_log_scale:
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
        base = GaussianKernel(
            ard_num_dims=input_dim,
            lengthscale_constraint=length_c,
        )
        kernel = LogScaleKernel(base, outputscale_constraint=out_c)
        likelihood = LogGaussianLikelihood(noise_constraint=noise_c)
        model = gpplus.models.GPR(
            X_train, y_train, likelihood=likelihood, kernel_module=kernel
        )
    else:
        # Config C: non-log ScaleKernel(RBF) + SoftClamp/Interval on raw params.
        # SoftClamp was designed for log10 raw space; here it still bounds raw
        # lengthscale/outputscale/noise for a controlled −log ablation.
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
        # Use ExactGPModel shell so train_eval_gp / GPTrainer can still wrap it;
        # alternatively GPR with custom modules.
        model = gpplus.models.GPR(
            X_train,
            y_train,
            likelihood=likelihood,
            mean_module=mean,
            kernel_module=covar,
        )

    if cfg.constraint_style == "interval" and cfg.use_log_scale:
        # Belt-and-suspenders: ensure no SoftClamp remains.
        replace_softclamp_with_interval(model)

    dtype = defaults.DTYPE_GP or defaults.get_dtype_gp()
    return model.to(dtype=dtype)
