"""2D LML landscapes for Fig.1 1D toys (opt_study A__12 path).

Reuses ``gp-private/experiments_opt_study/lml_surface_change_of_variables.py``:
omega × log10(outputscale) transformed space vs lengthscale × σ² original space,
fixed nugget panels — so search-space / gradient improvements are visible.

Requires local checkout:
  C:\\Users\\kianb\\Repos\\gp-private\\experiments_opt_study
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

import defaults
from data import ONEDIM_BOUNDS, ONEDIM_GENERATORS

_HERE = Path(__file__).resolve().parent
_OPT_STUDY = Path(r"C:\Users\kianb\Repos\gp-private\experiments_opt_study")
_REG = _HERE.parent / "experiments_regression"


def _ensure_opt_study_path() -> Path:
    if not _OPT_STUDY.is_dir():
        raise FileNotFoundError(
            f"opt_study not found at {_OPT_STUDY}. "
            "LML landscapes need gp-private/experiments_opt_study on this machine."
        )
    for p in (_OPT_STUDY, _REG, _HERE.parent):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
    return _OPT_STUDY


def _load_onedim_train(
    problem: str,
    *,
    n_train: int = 20,
    noise: float = 0.0,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Noise-free Fig.1-style train set (standardized like brittleness suite)."""
    import gpplus
    from gpplus.utils import set_seed

    set_seed(seed)
    gen = ONEDIM_GENERATORS[problem]
    bounds = ONEDIM_BOUNDS[problem]
    X_train, y_train, _X_test, _y_test = gen(
        n_train=n_train,
        n_test=500,
        x_bounds=bounds,
        train_noise=noise,
        test_noise=noise,
        noise_type=defaults.NOISE_TYPE,
        seed=seed,
    )
    dtype = defaults.DTYPE_GP or defaults.get_dtype_gp()
    X_train = X_train.detach().clone().to(dtype=dtype)
    y_train = y_train.detach().clone().to(dtype=dtype)
    if defaults.STANDARDIZE_X:
        Xscaler = gpplus.utils.UniformScaler(scale_to_neg_one=True)
        Xscaler.fit(X_train)
        X_train = Xscaler.transform(X_train)
    if defaults.STANDARDIZE_Y:
        Yscaler = gpplus.utils.StandardScaler()
        Yscaler.fit(y_train)
        y_train = Yscaler.transform(y_train)
    return X_train, y_train


def run_lml_for_problem(
    problem: str,
    out_dir: Path,
    *,
    n_train: int = 20,
    n_grid: int = 81,
    seed: int = 42,
) -> dict:
    """Write stacked original-vs-transformed LML panels for one Fig.1 toy."""
    _ensure_opt_study_path()
    from lml_surface_change_of_variables import run_lml_1d_toy_omega_outputscale_study

    X_train, y_train = _load_onedim_train(problem, n_train=n_train, seed=seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Mid-of-bounds markers (no fitted point required for search-space compare).
    learned_omega = 0.0
    learned_s = 0.0
    result = run_lml_1d_toy_omega_outputscale_study(
        save_path=out_dir,
        problem_name=problem,
        train_x=X_train,
        y_used=y_train,
        learned_omega=learned_omega,
        learned_s=learned_s,
        nugget_values=(2.5e-4, 2.5e-3, 2.5e-2),
        n_grid=int(n_grid),
        compare_search_spaces=True,
        zoom_lml_around_coarse_best=True,
        mark_learned_point=False,
        figure_title=f"{problem}: LML search space (transformed vs original)",
    )
    meta = {
        "problem": problem,
        "n_train": n_train,
        "seed": seed,
        "n_grid": n_grid,
        "out_dir": str(out_dir),
        "opt_study": str(_OPT_STUDY),
        "result_keys": list(result) if isinstance(result, dict) else None,
    }
    (out_dir / "lml_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_all_onedim_lml(
    results_dir: Path | None = None,
    *,
    problems: list[str] | None = None,
    n_grid: int = 81,
) -> list[dict]:
    """LML landscapes for all (or selected) Fig.1 toys."""
    results_dir = Path(results_dir or (defaults.RESULTS_DIR / "lml_onedim"))
    probs = list(problems) if problems else list(ONEDIM_GENERATORS)
    metas = []
    for p in probs:
        print(f"LML landscape: {p}", flush=True)
        metas.append(
            run_lml_for_problem(
                p,
                results_dir / p,
                n_grid=n_grid,
            )
        )
    summary_path = results_dir / "lml_onedim_summary.json"
    summary_path.write_text(json.dumps(metas, indent=2), encoding="utf-8")
    print(f"Wrote {summary_path}", flush=True)
    return metas


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Fig.1 1D LML landscapes (opt_study A__12 path)")
    p.add_argument("--problems", nargs="*", default=None)
    p.add_argument("--results-dir", type=Path, default=None)
    p.add_argument("--n-grid", type=int, default=81)
    args = p.parse_args(argv)
    run_all_onedim_lml(args.results_dir, problems=args.problems, n_grid=args.n_grid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
