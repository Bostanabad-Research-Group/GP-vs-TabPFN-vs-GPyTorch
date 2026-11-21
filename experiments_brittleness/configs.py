"""Named configs A–F for T-Brittle (see design §2 / §2.1)."""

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


CONFIGS: dict[str, AblationConfig] = {
    "A": AblationConfig(
        id="A",
        name="GPyTorch-default MLE",
        stack="gpytorch",
        use_log_scale=False,
        constraint_style="gpytorch_default",
        num_inits=16,
        init_policy="gpytorch_n01",
        primary=True,
        notes="Failure baseline; softplus / Positive; N(0,0.1) raw inits.",
    ),
    "B": AblationConfig(
        id="B",
        name="Full careful MLE (GP+ package)",
        stack="gpplus",
        use_log_scale=True,
        constraint_style="softclamp",
        num_inits=16,
        init_policy="gpplus",
        primary=True,
        notes="Mitigated reference — not claimed as new algorithm.",
    ),
    "C": AblationConfig(
        id="C",
        name="−log",
        stack="gpplus",
        use_log_scale=False,
        constraint_style="softclamp",
        num_inits=16,
        init_policy="gpplus",
        primary=True,
        notes="Isolates log10 reparam; SoftClamp kept where applicable.",
    ),
    "D": AblationConfig(
        id="D",
        name="−SoftClamp (hard Interval)",
        stack="gpplus",
        use_log_scale=True,
        constraint_style="interval",
        num_inits=16,
        init_policy="gpplus",
        primary=True,
        notes="R2.1 SoftClamp vs hard Interval at same numeric bounds.",
    ),
    "E": AblationConfig(
        id="E",
        name="−multi-start",
        stack="gpplus",
        use_log_scale=True,
        constraint_style="softclamp",
        num_inits=1,
        init_policy="gpplus",
        primary=True,
        notes="Prefer --e-from-b (restart-0 of B) to avoid a fifth full suite.",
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
        notes="Optional appendix strip; same as B except basic all-Normal inits.",
    ),
}

PRIMARY_IDS = tuple(c.id for c in CONFIGS.values() if c.primary)
OPTIONAL_IDS = tuple(c.id for c in CONFIGS.values() if not c.primary)


def get_config(config_id: str) -> AblationConfig:
    key = config_id.strip().upper()
    if key not in CONFIGS:
        raise KeyError(f"Unknown config {config_id!r}; expected one of {sorted(CONFIGS)}")
    return CONFIGS[key]
