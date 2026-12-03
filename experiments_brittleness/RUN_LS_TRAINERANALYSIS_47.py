#!/usr/bin/env python3
"""LS-only rerun on the paper 47 settings (15 1D + 32 multi-D), 10 seeds each.

Excludes Rosenbrock and σ=0 multi-D cells (tables use 0.002 and 0.08 only).
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import run_suite

_TABLE_MULTID_PROBLEMS = [
    "wing",
    "buckling",
    "borehole",
    "griewank",
    "zakharov",
    "ackley",
    "dixon_price",
]
_TABLE_NOISES = ("0.002", "0.08")


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d")


def main(argv: list[str] | None = None) -> int:
    stamp = _stamp()
    base = _HERE / "results" / f"multid_fullbench_LS_traineranalysis_{stamp}"
    base.mkdir(parents=True, exist_ok=True)

    common = [
        "--yes",
        "--configs",
        "LS",
        "--continue-on-error",
        "--skip-existing",
        "--results-dir",
        str(base),
    ]

    rc1 = run_suite.main(
        [
            *common,
            "--noises",
            *_TABLE_NOISES,
            "--problems",
            *_TABLE_MULTID_PROBLEMS,
        ]
    )
    rc2 = run_suite.main([*common, "--onedim"])
    return rc1 or rc2


if __name__ == "__main__":
    raise SystemExit(main())