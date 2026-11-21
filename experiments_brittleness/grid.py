"""Minimal Problem × train_size × noise × seed grid (design §3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import defaults


@dataclass(frozen=True)
class ProblemSpec:
    name: str  # wing | buckling | griewank
    dimensions: int  # input dim used for N = train_size * dimensions
    train_sizes: tuple[int, ...]  # multipliers (10D / 40D style)
    noises: tuple[float, ...]
    notes: str = ""


# Match actual generators in experiments_regression (design §3 N targets):
#   wing SF: 10 continuous inputs after drop-source; N = train_size * 10 → 50, 200
#   buckling SF: 4D; N = train_size * 4 → 40, 160
#   griewank: D=10 primary; N = train_size * 10 → 100, 400
# Note: design doc lists Wing D=5; this repo's SF wing is 10 continuous — keep N=50/200.
PROBLEMS: dict[str, ProblemSpec] = {
    "wing": ProblemSpec(
        name="wing",
        dimensions=10,
        train_sizes=(5, 20),  # N=50, 200 (design); A1 full suite often uses 10/40
        noises=(0.0, 0.08),
        notes="SF wing, drop source col; 10 continuous inputs.",
    ),
    "buckling": ProblemSpec(
        name="buckling",
        dimensions=4,
        train_sizes=(10, 40),  # N=40, 160
        noises=(0.0, 0.08),
        notes="MF buckling folds helper; SF-style single source.",
    ),
    "griewank": ProblemSpec(
        name="griewank",
        dimensions=10,
        train_sizes=(10, 40),  # N=100, 400
        noises=(0.0, 0.08),
        notes="High-D brittle cell; D=10 primary (not full Dx factorial).",
    ),
}

# Paper Fig. 1 toys (A22) — additive GPyTorch→GP+ ablations + LML landscapes.
# N = train_size * dimensions with D=1 → N=20; noise-free matches the paper 1D figure.
ONEDIM_PROBLEMS: dict[str, ProblemSpec] = {
    name: ProblemSpec(
        name=name,
        dimensions=1,
        train_sizes=(20,),
        noises=(0.0,),
        notes=f"Fig.1 1D toy ({name}); matched to experiments_regression A22 / opt_study style.",
    )
    for name in (
        "discontinuity",
        "triangle_wave",
        "chirp",
        "localized_bump",
        "damped_sine",
    )
}

ALL_PROBLEMS: dict[str, ProblemSpec] = {**PROBLEMS, **ONEDIM_PROBLEMS}


@dataclass(frozen=True)
class Cell:
    problem: str
    dimensions: int
    train_size: int
    noise: float
    seed_index: int  # 0 .. NUM_SEEDS-1
    config_id: str

    @property
    def n_train(self) -> int:
        return int(self.train_size * self.dimensions)

    @property
    def run_seed(self) -> int:
        return int(defaults.SEED + self.seed_index)

    def slug(self) -> str:
        return (
            f"{self.problem}_D{self.dimensions}_ts{self.train_size}_"
            f"n{self.noise}_seed{self.seed_index}_cfg{self.config_id}"
        )


# Optional F strip: 1–2 brittle cells only (design §2.1)
F_STRIP_CELLS: tuple[tuple[str, int, float], ...] = (
    ("griewank", 10, 0.08),
    ("buckling", 10, 0.08),
)


def iter_primary_cells(
    problems: Sequence[str] | None = None,
    config_ids: Sequence[str] | None = None,
    train_sizes: Sequence[int] | None = None,
    noises: Sequence[float] | None = None,
    seed_indices: Sequence[int] | None = None,
    include_onedim: bool = False,
) -> Iterator[Cell]:
    from configs import PRIMARY_IDS

    catalog = {**PROBLEMS, **(ONEDIM_PROBLEMS if include_onedim else {})}
    if problems:
        probs = list(problems)
        catalog = {**PROBLEMS, **ONEDIM_PROBLEMS}
    else:
        probs = list(PROBLEMS)
        if include_onedim:
            probs.extend(ONEDIM_PROBLEMS)
    cfgs = [c.upper() for c in (config_ids or PRIMARY_IDS)]
    seeds = list(seed_indices) if seed_indices is not None else list(range(defaults.NUM_SEEDS))

    for pname in probs:
        spec = catalog[pname]
        ts_list = list(train_sizes) if train_sizes is not None else list(spec.train_sizes)
        noise_list = list(noises) if noises is not None else list(spec.noises)
        for ts in ts_list:
            for noise in noise_list:
                for seed_i in seeds:
                    for cfg in cfgs:
                        yield Cell(
                            problem=pname,
                            dimensions=spec.dimensions,
                            train_size=int(ts),
                            noise=float(noise),
                            seed_index=int(seed_i),
                            config_id=cfg,
                        )


def iter_onedim_cells(
    config_ids: Sequence[str] | None = None,
    seed_indices: Sequence[int] | None = None,
) -> Iterator[Cell]:
    """Fig.1 1D toys × additive configs (noise-free N=20)."""
    return iter_primary_cells(
        problems=list(ONEDIM_PROBLEMS),
        config_ids=config_ids,
        seed_indices=seed_indices,
        include_onedim=True,
    )


def iter_f_strip_cells(
    seed_indices: Sequence[int] | None = None,
) -> Iterator[Cell]:
    seeds = list(seed_indices) if seed_indices is not None else list(range(defaults.NUM_SEEDS))
    for pname, ts, noise in F_STRIP_CELLS:
        spec = PROBLEMS[pname]
        for seed_i in seeds:
            yield Cell(
                problem=pname,
                dimensions=spec.dimensions,
                train_size=int(ts),
                noise=float(noise),
                seed_index=int(seed_i),
                config_id="F",
            )


def primary_job_count() -> int:
    return sum(1 for _ in iter_primary_cells())
