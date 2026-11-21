"""SoftClamp ↔ hard Interval utilities (config D / R2.1)."""

from __future__ import annotations

import torch
from gpytorch.constraints import Interval

from gpplus.constraints import SoftClamp


def replace_softclamp_with_interval(model: torch.nn.Module) -> int:
    """Replace every SoftClamp on ``model`` with a hard Interval at the same bounds.

    Returns the number of constraints replaced.
    """
    n = 0
    for module in model.modules():
        constraints = getattr(module, "_constraints", None)
        if not constraints:
            continue
        for param_name, constraint in list(constraints.items()):
            if isinstance(constraint, SoftClamp):
                lb = float(constraint.lower_bound.detach().cpu().item())
                ub = float(constraint.upper_bound.detach().cpu().item())
                module.register_constraint(param_name, Interval(lb, ub))
                n += 1
    return n


def count_softclamp(model: torch.nn.Module) -> int:
    n = 0
    for module in model.modules():
        constraints = getattr(module, "_constraints", None) or {}
        for constraint in constraints.values():
            if isinstance(constraint, SoftClamp):
                n += 1
    return n
