#!/usr/bin/env python3
"""CLI for the R1 brittleness ablation suite (add-from-GPyTorch).

Default is dry-run (list jobs). Pass ``--yes`` to actually train.
Do not launch the full primary grid while MAP owns the Lab PC.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_REG = _ROOT / "experiments_regression"
for p in (_REG, _ROOT, _HERE):
    s = str(p)
    if s in sys.path:
        sys.path.remove(s)
sys.path[:0] = [str(_HERE), str(_ROOT), str(_REG)]

import defaults
from configs import LEGACY_IDS, OPTIONAL_IDS, PRIMARY_IDS
from grid import (
    ONEDIM_PROBLEMS,
    iter_f_strip_cells,
    iter_onedim_cells,
    iter_primary_cells,
    primary_job_count,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="R1 brittleness ablation suite (add-from-GPyTorch T-Brittle)"
    )
    p.add_argument(
        "--yes",
        action="store_true",
        help="Actually run trainings. Without this flag, only list jobs (dry-run).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Force dry-run even if --yes is set.",
    )
    p.add_argument(
        "--configs",
        nargs="+",
        default=None,
        help=(
            f"Config IDs (default primary {list(PRIMARY_IDS)}). "
            f"Optional: {list(OPTIONAL_IDS)}. Legacy leave-one: {list(LEGACY_IDS)}."
        ),
    )
    p.add_argument(
        "--legacy-leave-one",
        action="store_true",
        help="Use superseded A–E leave-one-from-GP+ IDs instead of G0/L/LS/LSI/P.",
    )
    p.add_argument(
        "--problems",
        nargs="+",
        default=None,
        help=(
            "Subset: wing buckling griewank + Fig.1 toys "
            f"({', '.join(ONEDIM_PROBLEMS)})."
        ),
    )
    p.add_argument("--train-sizes", nargs="+", type=int, default=None)
    p.add_argument("--noises", nargs="+", type=float, default=None)
    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Seed indices (0..NUM_SEEDS-1)",
    )
    p.add_argument(
        "--f-strip",
        action="store_true",
        help="Run optional F init-policy strip only.",
    )
    p.add_argument(
        "--onedim",
        action="store_true",
        help="Fig.1 1D toys only (additive configs × N=20 noise-free).",
    )
    p.add_argument(
        "--include-onedim",
        action="store_true",
        help="Append Fig.1 1D toys to the multi-D primary grid.",
    )
    p.add_argument(
        "--lml",
        action="store_true",
        help="Also write 2D LML landscapes (opt_study A__12 path).",
    )
    p.add_argument(
        "--lml-only",
        action="store_true",
        help="Skip train cells; only LML landscapes for Fig.1 toys.",
    )
    p.add_argument(
        "--lml-grid",
        type=int,
        default=81,
        help="LML grid resolution per axis (default 81).",
    )
    p.add_argument(
        "--results-dir",
        type=Path,
        default=defaults.RESULTS_DIR,
        help="Output directory for per-cell JSON",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run at most N jobs (after filtering).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    dry = (not args.yes) or args.dry_run

    if args.lml_only:
        cells = []
    elif args.f_strip:
        cells = list(iter_f_strip_cells(seed_indices=args.seeds))
    elif args.onedim:
        cfgs = [c.upper() for c in args.configs] if args.configs else None
        cells = list(iter_onedim_cells(config_ids=cfgs, seed_indices=args.seeds))
    else:
        if args.configs is not None:
            cfgs = [c.upper() for c in args.configs]
        elif args.legacy_leave_one:
            cfgs = list(LEGACY_IDS[:5])  # A–E
        else:
            cfgs = list(PRIMARY_IDS)
        cells = list(
            iter_primary_cells(
                problems=args.problems,
                config_ids=cfgs,
                train_sizes=args.train_sizes,
                noises=args.noises,
                seed_indices=args.seeds,
                include_onedim=bool(args.include_onedim),
            )
        )

    if args.limit is not None:
        cells = cells[: max(0, args.limit)]

    print(f"Brittleness suite: {len(cells)} job(s)  dry_run={dry}")
    print(
        f"Primary add-from-GPyTorch count (G0/L/LS/LSI/P × multi-D grid × seeds): "
        f"{primary_job_count()}"
    )
    if cells:
        print(f"Configs sample: {[c.config_id for c in cells[:5]]}{'...' if len(cells) > 5 else ''}")
    for i, cell in enumerate(cells):
        print(f"  [{i+1}/{len(cells)}] {cell.slug()}")
        if dry:
            continue
        from train_cell import run_cell

        out = run_cell(cell, results_dir=args.results_dir, dry_run=False)
        print(f"      -> {out}")

    if args.lml or args.lml_only:
        lml_dir = Path(args.results_dir) / "lml_onedim"
        print(f"LML landscapes -> {lml_dir}  dry_run={dry}")
        if not dry:
            from lml_landscapes import run_all_onedim_lml

            onedim_probs = None
            if args.problems:
                onedim_probs = [p for p in args.problems if p in ONEDIM_PROBLEMS]
                if not onedim_probs:
                    onedim_probs = list(ONEDIM_PROBLEMS)
            run_all_onedim_lml(
                lml_dir,
                problems=onedim_probs,
                n_grid=args.lml_grid,
            )

    if dry:
        print(
            "\nDry-run only. Re-run with --yes after MAP frees Lab PC "
            "(do not overlap heavy CPU with MAP PID)."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
