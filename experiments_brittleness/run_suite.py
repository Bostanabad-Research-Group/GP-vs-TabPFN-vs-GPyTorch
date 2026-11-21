#!/usr/bin/env python3
"""CLI for the R1 brittleness ablation suite.

Default is dry-run (list jobs). Pass ``--yes`` to actually train.
Do not launch the full primary grid unless Kian authorizes Lab PC runs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as ``python run_suite.py`` from this directory.
# Keep this package ahead of experiments_regression so ``import defaults`` is local.
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_REG = _ROOT / "experiments_regression"
for p in (_REG, _ROOT, _HERE):
    s = str(p)
    if s in sys.path:
        sys.path.remove(s)
sys.path[:0] = [str(_HERE), str(_ROOT), str(_REG)]

import defaults
from configs import OPTIONAL_IDS, PRIMARY_IDS
from grid import iter_f_strip_cells, iter_primary_cells, primary_job_count


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="R1 brittleness ablation suite (T-Brittle)")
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
        help=f"Config IDs (default: primary {list(PRIMARY_IDS)}). Optional: {list(OPTIONAL_IDS)}",
    )
    p.add_argument(
        "--problems",
        nargs="+",
        default=None,
        help="Subset of problems: wing buckling griewank",
    )
    p.add_argument("--train-sizes", nargs="+", type=int, default=None)
    p.add_argument("--noises", nargs="+", type=float, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None, help="Seed indices (0..NUM_SEEDS-1)")
    p.add_argument(
        "--f-strip",
        action="store_true",
        help="Run optional F init-policy strip only (design §2.1).",
    )
    p.add_argument(
        "--e-from-b",
        action="store_true",
        help="Skip config E jobs (score E offline from B restart-0 later).",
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

    if args.f_strip:
        cells = list(iter_f_strip_cells(seed_indices=args.seeds))
    else:
        cfgs = args.configs
        if cfgs is None:
            cfgs = list(PRIMARY_IDS)
        cfgs = [c.upper() for c in cfgs]
        if args.e_from_b:
            cfgs = [c for c in cfgs if c != "E"]
        cells = list(
            iter_primary_cells(
                problems=args.problems,
                config_ids=cfgs,
                train_sizes=args.train_sizes,
                noises=args.noises,
                seed_indices=args.seeds,
            )
        )

    if args.limit is not None:
        cells = cells[: max(0, args.limit)]

    print(f"Brittleness suite: {len(cells)} job(s)  dry_run={dry}")
    print(f"Primary full count (A–E × grid × seeds): {primary_job_count()}")
    for i, cell in enumerate(cells):
        print(f"  [{i+1}/{len(cells)}] {cell.slug()}")
        if dry:
            continue
        from train_cell import run_cell

        out = run_cell(cell, results_dir=args.results_dir, dry_run=False)
        print(f"      -> {out}")

    if dry:
        print("\nDry-run only. Re-run with --yes to train (Lab PC; do not launch full grid casually).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
