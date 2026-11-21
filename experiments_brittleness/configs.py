"""Named configs for T-Brittle — **add levers from GPyTorch defaults**.

Kian (2026-11-20): leave-one-from-GP+ (old A–E) was the wrong contrast.
Primary design matches the real GPyTorch-vs-GP+ regression patterns:
log10 reparam, SoftClamp, and GP+ Sobol typed multi-start inits, added onto
a GPyTorch-default base under a matched L-BFGS budget.

Legacy leave-one IDs (A–F) remain in ``LEGACY_CONFIGS`` for old result dirs only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ConstraintStyle = Literal["gpytorch_default", "softclamp", "interval"]
InitPolicy = Literal["gpytorch_n01", "gpplus", "basic_normal"]
Stack = Literal["gpytorch", "gpplus"]


@dataclass(frozen=True)
class AblationConfig:
    id: str
    name: str
    stack: Stack
    use_log_scale: bool
    constraint_style: ConstraintStyle
    num_inits: int
    init_policy: InitPolicy
    primary: bool
    notes: str


# ---------------------------------------------------------------------------
# Primary: GPyTorch base + add levers → full GP+
# ---------------------------------------------------------------------------
CONFIGS: dict[str, AblationConfig] = {
    "G0": AblationConfig(
        id="G0",
        name="GPyTorch defaults",
        stack="gpytorch",
        use_log_scale=False,
        constraint_style="gpytorch_default",
        num_inits=16,
        init_policy="gpytorch_n01",
        primary=True,
        notes=(
            "Paper GPyTorch baseline: ExactGP + softplus/Positive, "
            "i.i.d. N(0,0.1) raw inits ×16, L-BFGS (experiments_regression/*_gpytorch.py)."
        ),
    ),
    "L": AblationConfig(
        id="L",
        name="+log10 reparam",
        stack="gpplus",
        use_log_scale=True,
        constraint_style="interval",
        num_inits=16,
        init_policy="gpytorch_n01",
        primary=True,
        notes=(
            "Add log10 lengthscale/outputscale/noise only. Hard Interval at SoftClamp "
            "numeric bounds (not SoftClamp). Keep GPyTorch-style N(0,0.1) inits."
        ),
    ),
    "LS": AblationConfig(
        id="LS",
        name="+log + SoftClamp",
        stack="gpplus",
        use_log_scale=True,
        constraint_style="softclamp",
        num_inits=16,
        init_policy="gpytorch_n01",
        primary=True,
        notes=(
            "Add SoftClamp on log10 raw space (paper bounds). Still N(0,0.1) inits — "
            "isolates SoftClamp vs Interval (L) without changing init law."
        ),
    ),
    "LSI": AblationConfig(
        id="LSI",
        name="+log + SoftClamp + GP+ inits",
        stack="gpplus",
        use_log_scale=True,
        constraint_style="softclamp",
        num_inits=16,
        init_policy="gpplus",
        primary=True,
        notes=(
            "Add GP+ multi-start init policy (Sobol + type-specific Normal/Uniform on nugget). "
            "This is the 'multi-start quality' lever vs LS (same count=16)."
        ),
    ),
    "P": AblationConfig(
        id="P",
        name="Full careful MLE (GP+ package)",
        stack="gpplus",
        use_log_scale=True,
        constraint_style="softclamp",
        num_inits=16,
        init_policy="gpplus",
        primary=True,
        notes=(
            "Full GP+ train_eval_gp path — mitigated reference, not novelty. "
            "Should track LSI; keeps package entrypoint honest vs hand-built stack."
        ),
    ),
}

# Optional / appendix
OPTIONAL: dict[str, AblationConfig] = {
    "G1": AblationConfig(
        id="G1",
        name="GPyTorch defaults, 1 init",
        stack="gpytorch",
        use_log_scale=False,
        constraint_style="gpytorch_default",
        num_inits=1,
        init_policy="gpytorch_n01",
        primary=False,
        notes="Restart-*count* strip from G0 (optional). Primary multi-start lever is LSI vs LS.",
    ),
    "F": AblationConfig(
        id="F",
        name="Init-policy / nugget-start-height",
        stack="gpplus",
        use_log_scale=True,
        constraint_style="softclamp",
        num_inits=16,
        init_policy="basic_normal",
        primary=False,
        notes="Optional: same as P/LSI except all-Normal nugget init (appendix).",
    ),
}

# Legacy leave-one-from-GP+ (superseded; keep IDs for old result folders)
LEGACY_CONFIGS: dict[str, AblationConfig] = {
    "A": AblationConfig(
        id="A",
        name="[legacy] GPyTorch-default MLE",
        stack="gpytorch",
        use_log_scale=False,
        constraint_style="gpytorch_default",
        num_inits=16,
        init_policy="gpytorch_n01",
        primary=False,
        notes="Superseded by G0.",
    ),
    "B": AblationConfig(
        id="B",
        name="[legacy] Full careful MLE (GP+)",
        stack="gpplus",
        use_log_scale=True,
        constraint_style="softclamp",
        num_inits=16,
        init_policy="gpplus",
        primary=False,
        notes="Superseded by P.",
    ),
    "C": AblationConfig(
        id="C",
        name="[legacy] −log",
        stack="gpplus",
        use_log_scale=False,
        constraint_style="softclamp",
        num_inits=16,
        init_policy="gpplus",
        primary=False,
        notes="Leave-one-from-GP+; SoftClamp on natural scale was ill-posed / NaN Cholesky.",
    ),
    "D": AblationConfig(
        id="D",
        name="[legacy] −SoftClamp (hard Interval)",
        stack="gpplus",
        use_log_scale=True,
        constraint_style="interval",
        num_inits=16,
        init_policy="gpplus",
        primary=False,
        notes="Leave-one-from-GP+; use L vs LS for SoftClamp add instead.",
    ),
    "E": AblationConfig(
        id="E",
        name="[legacy] −multi-start (1 init)",
        stack="gpplus",
        use_log_scale=True,
        constraint_style="softclamp",
        num_inits=1,
        init_policy="gpplus",
        primary=False,
        notes="Leave-one-from-GP+; prefer LSI vs LS (init policy) or optional G1.",
    ),
}

# Merge lookup (primary CONFIGS win on key clash — none expected)
ALL_CONFIGS: dict[str, AblationConfig] = {**LEGACY_CONFIGS, **OPTIONAL, **CONFIGS}

PRIMARY_IDS = tuple(c.id for c in CONFIGS.values() if c.primary)
OPTIONAL_IDS = tuple(OPTIONAL.keys())
LEGACY_IDS = tuple(LEGACY_CONFIGS.keys())


def get_config(config_id: str) -> AblationConfig:
    key = config_id.strip().upper()
    if key not in ALL_CONFIGS:
        raise KeyError(
            f"Unknown config {config_id!r}; expected one of {sorted(ALL_CONFIGS)}"
        )
    return ALL_CONFIGS[key]
