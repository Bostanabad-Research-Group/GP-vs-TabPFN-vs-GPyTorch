"""Init policies for configs B/F (and hooks for C/D/E)."""

from __future__ import annotations

from typing import Any, Dict, Optional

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

    def __init__(self, num_runs: int, seed: int = None, parameter_configs: Optional[Dict[str, Dict[str, Any]]] = None):
        merged = basic_normal_parameter_configs()
        if parameter_configs:
            merged.update(parameter_configs)
        super().__init__(num_runs=num_runs, seed=seed, parameter_configs=merged)


def initializer_for_policy(init_policy: str):
    if init_policy in ("gpplus",):
        return DefaultParameterInitializer
    if init_policy in ("basic_normal", "basic"):
        return BasicNormalParameterInitializer
    if init_policy in ("gpytorch_n01",):
        return None  # handled inside gpytorch_train_eval reinit
    raise ValueError(f"Unknown init_policy {init_policy!r}")
