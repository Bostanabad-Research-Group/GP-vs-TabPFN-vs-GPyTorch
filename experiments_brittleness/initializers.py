"""Init policies for add-from-GPyTorch configs (G0/L/LS/LSI/P/F/G1)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from gpplus.training.parameter_initializer import DefaultParameterInitializer


def gpplus_initializer_class():
    return DefaultParameterInitializer


def basic_normal_parameter_configs() -> Dict[str, Dict[str, Any]]:
    """All-Normal 'basic' init law (config F) — library-like, including nugget.

    Contrasts GP+ default: Normal on lengthscale/outputscale, Uniform on nugget.
    """
    return {
        "raw_lengthscale": {"method": "normal", "mean": -2.0, "std": 2.0},
        "raw_outputscale": {"method": "normal", "mean": -2.0, "std": 0.5},
        "raw_noise": {"method": "normal", "mean": -2.0, "std": 1.0},
        "constant": {"method": "normal", "mean": 0.0, "std": 1.0},
    }


class BasicNormalParameterInitializer(DefaultParameterInitializer):
    """Same Sobol plumbing as GP+, but overrides type configs to all-Normal (incl. nugget)."""

    def __init__(
        self,
        num_runs: int,
        seed: int = None,
        parameter_configs: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        merged = basic_normal_parameter_configs()
        if parameter_configs:
            merged.update(parameter_configs)
        super().__init__(num_runs=num_runs, seed=seed, parameter_configs=merged)


class GpytorchN01ParameterInitializer(DefaultParameterInitializer):
    """Match ``gpytorch_train_eval._reinit_gp_hyperparams``: i.i.d. N(0, 0.1) on raw params.

    Used for L / LS so those arms differ from G0 only on log / SoftClamp, not init law.
    Sobol plumbing from the parent is unused; ``initialize`` overwrites with N(0,0.1).
    """

    def initialize(self, model, run_index: int = 0):  # noqa: ARG002
        rng = torch.Generator()
        # Deterministic per (seed, run_index) when seed was set on construction.
        base = 0 if self.seed is None else int(self.seed)
        rng.manual_seed(base + int(run_index) * 10007)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                # Match GPyTorch baseline: only reinit raw hypers / mean constant.
                lname = name.lower()
                if any(
                    k in lname
                    for k in (
                        "raw_noise",
                        "raw_lengthscale",
                        "raw_outputscale",
                        "constant",
                    )
                ):
                    param.data.normal_(mean=0.0, std=0.1, generator=rng)
        return model


def initializer_for_policy(init_policy: str):
    if init_policy in ("gpplus",):
        return DefaultParameterInitializer
    if init_policy in ("basic_normal", "basic"):
        return BasicNormalParameterInitializer
    if init_policy in ("gpytorch_n01",):
        # G0/G1: handled inside gpytorch_train_eval reinit.
        # L/LS: use GpytorchN01ParameterInitializer on GP+ models.
        return GpytorchN01ParameterInitializer
    raise ValueError(f"Unknown init_policy {init_policy!r}")
