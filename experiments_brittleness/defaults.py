"""Trainer / preprocess defaults for the R1 brittleness suite.

Matched to ``experiments_regression/defaults.py`` L-BFGS budget so A–E differ
only on Sec. 3.2 levers (+ GPyTorch baseline), not optimizer settings.
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REG = _HERE.parent / "experiments_regression"
# Append (do not prepend) so this package's modules win over experiments_regression.
if str(_REG) not in sys.path:
    sys.path.append(str(_REG))

# --- matched regression trainer budget ---
X_STANDARDIZE_METHOD = 2  # Uniform [-1, 1]
STANDARDIZE_X = True
STANDARDIZE_Y = True

NUM_SEEDS = 3  # design: 3 fixed seeds (not full NUM_RUNS=10)
SEED = 42
SEED_TRAINER = None

TRAINER_NUM_INITS = 16
TRAINER_NUM_EPOCHS = 1
TRAINER_LR = None
TRAINER_CONVERGENCE_PATIENCE = 10
TRAINER_MIN_EPOCHS = 0
TRAINER_MIN_LOSS_CHANGE = 1e-7
TRAINER_CHOLESKY_JITTER = 1e-6
TRAINER_OPTIMIZER_KWARGS = {
    "max_iter": 2000,
    "max_eval": 5000,
    "tolerance_grad": 1e-5,
    "tolerance_change": 1e-9,
    "history_size": 10,
}
TRAINER_GP_DEVICE = "cpu"
NOISE_TYPE = "gaussian"
WARNINGS_IGNORE = True


def get_optimizer_class():
    from gpplus.training.optimizers import LBFGSScipy

    return LBFGSScipy


def get_initializer_class():
    from gpplus.training.parameter_initializer import DefaultParameterInitializer

    return DefaultParameterInitializer


def get_dtype_gp():
    import torch

    return torch.float64


# Lazy aliases used by train code (resolved on first attribute access via helpers above).
TRAINER_OPTIMIZER_CLASS = None  # set in _resolve_torch_deps()
TRAINER_INITIALIZER_CLASS = None
DTYPE_GP = None


def _resolve_torch_deps() -> None:
    global TRAINER_OPTIMIZER_CLASS, TRAINER_INITIALIZER_CLASS, DTYPE_GP
    if TRAINER_OPTIMIZER_CLASS is None:
        TRAINER_OPTIMIZER_CLASS = get_optimizer_class()
        TRAINER_INITIALIZER_CLASS = get_initializer_class()
        DTYPE_GP = get_dtype_gp()

NUM_TEST = 5000

# SoftClamp numeric bounds (log10 raw space) — paper / GP+ defaults
SOFTCLAMP_LENGTHSCALE = (-6.0, 3.0)
SOFTCLAMP_OUTPUTSCALE = (-5.0, 4.0)
SOFTCLAMP_NOISE = (-7.0, -1.0)  # LogGaussianLikelihood default log10 noise bounds
SOFTCLAMP_MARGIN = 1e-2

# SoftClamp on *natural* positive hypers (config S: +SoftClamp on GPyTorch stack)
# = 10**log10 SoftClamp bounds so the physical range matches the GP+ package.
SOFTCLAMP_NATURAL_LENGTHSCALE = (1e-6, 1e3)
SOFTCLAMP_NATURAL_OUTPUTSCALE = (1e-5, 1e4)
SOFTCLAMP_NATURAL_NOISE = (1e-7, 1e-1)

# Failure / quality thresholds (see design §4)
DEGENERATE_NOISE = 1e-12
QUALITY_FAIL_RRMSE_MULT = 2.0  # vs median RRMSE of config B on same cell

# Results root (relative to this package when run from cwd)
RESULTS_DIR = Path(__file__).resolve().parent / "results"
