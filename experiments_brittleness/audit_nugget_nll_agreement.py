#!/usr/bin/env python3
"""Preliminary NLL vs nugget agreement on existing brittleness cell JSON (restarts[] only)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


NLL_TOL_DEFAULT = 0.001
NOISE_RTOL_DEFAULT = 1e-4
ONEDIM_PROBLEMS = (
    "discontinuity",
    "triangle_wave",
    "chirp",
    "localized_bump",
    "damped_sine",
)
TABLE_ARMS = ("G0", "L", "LS", "P")


def _finite(x: Any) -> float | None:
    try:
        if x is None:
            return None
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def per_cell_metrics(
    data: dict, *, nll_tol: float, noise_rtol: float
) -> dict[str, Any] | None:
    restarts = [r for r in (data.get("restarts") or []) if isinstance(r, dict)]
    restarts = [
        r
        for r in restarts
        if r.get("init_index") not in ("best", "best_of_restarts", None)
        and not isinstance(r.get("init_index"), str)
    ]
    scored: list[tuple[float, dict]] = []
    for r in restarts:
        nll = _finite(r.get("nll"))
        if nll is not None:
            scored.append((nll, r))
    if not scored:
        return None

    best_nll = min(n for n, _ in scored)
    tied = [r for n, r in scored if abs(n - best_nll) <= nll_tol]
    ref = min(tied, key=lambda r: int(r.get("init_index", 0)))
    ref_noise = _finite(ref.get("noise"))

    n_nugget = 0
    noises: list[float] = []
    for _nll, r in scored:
        noise = _finite(r.get("noise"))
        if noise is None:
            continue
        noises.append(noise)
        if ref_noise is not None:
            tol = noise_rtol * max(abs(ref_noise), abs(noise), 1e-30)
            if abs(noise - ref_noise) <= tol:
                n_nugget += 1

    n_exact = 0
    if len(noises) == len(scored) and len(noises) == 16:
        first = noises[0]
        if all(n == first for n in noises):
            n_exact = 16

    n_nll = len(tied)
    return {
        "n_nll": n_nll,
        "n_nugget": n_nugget,
        "n_exact_nugget": n_exact,
        "best_nll": best_nll,
        "ref_noise": ref_noise,
        "n_restarts": len(scored),
        "delta_nll_minus_nugget": n_nll - n_nugget,
        "delta_nugget_minus_nll": n_nugget - n_nll,
    }


def load_cells(
    results_dir: Path, *, onedim_only: bool, nll_tol: float, noise_rtol: float
) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(results_dir.glob("*.json")):
        if path.name.endswith("_GP_Trainer_Analysis.json"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if data.get("status") != "ok":
            continue
        cell = data.get("cell") or {}
        cfg = str(cell.get("config_id", "")).upper()
        if cfg not in TABLE_ARMS:
            continue
        if onedim_only:
            if cell.get("problem") not in ONEDIM_PROBLEMS:
                continue
            if int(cell.get("dimensions", 0)) != 1:
                continue
        stats = per_cell_metrics(data, nll_tol=nll_tol, noise_rtol=noise_rtol)
        if not stats:
            continue
        rows.append(
            {
                **stats,
                "slug": cell.get("slug", path.stem),
                "problem": cell.get("problem"),
                "dimensions": cell.get("dimensions"),
                "noise": _finite(cell.get("noise")),
                "seed_index": cell.get("seed_index"),
                "config_id": cfg,
            }
        )
    return rows


def aggregate_medians(cells: list[dict]) -> list[dict]:
    by_key: dict[tuple, list[dict]] = defaultdict(list)
    for r in cells:
        key = (r["problem"], r["noise"], r["config_id"])
        by_key[key].append(r)
    out: list[dict] = []
    for (problem, noise, config_id), group in sorted(by_key.items()):
        out.append(
            {
                "problem": problem,
                "noise": noise,
                "config_id": config_id,
                "n_seeds": len(group),
                "median_n_nll": statistics.median([g["n_nll"] for g in group]),
                "median_n_nugget": statistics.median([g["n_nugget"] for g in group]),
                "median_n_exact_nugget": statistics.median([g["n_exact_nugget"] for g in group]),
                "n_nll_gt_nugget_cells": sum(1 for g in group if g["n_nll"] > g["n_nugget"] + 2),
                "n_nugget_gt_nll_cells": sum(1 for g in group if g["n_nugget"] > g["n_nll"] + 2),
            }
        )
    return out


def pick_showcase(cells: list[dict]) -> list[dict]:
    picks: list[dict] = []
    for slug in (
        "damped_sine_D1_ts20_n0.08_seed0_cfgLS",
        "chirp_D1_ts20_n0.08_seed0_cfgG0",
        "damped_sine_D1_ts20_n0.002_seed0_cfgG0",
    ):
        for r in cells:
            if r.get("slug") == slug:
                picks.append(r)
                break
    # add a strong n_nll >> n_nugget example if any
    skew = sorted(
        [r for r in cells if r["n_nll"] - r["n_nugget"] >= 4],
        key=lambda r: -(r["n_nll"] - r["n_nugget"]),
    )
    if skew and skew[0] not in picks:
        picks.append(skew[0])
    return picks[:4]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "results_dir",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parent
        / "results"
        / "onedim_fullbench_20261123_165005",
    )
    ap.add_argument("--multid", action="store_true", help="Also summarize multid_fullbench sibling")
    ap.add_argument("--nll-tol", type=float, default=NLL_TOL_DEFAULT)
    ap.add_argument("--noise-rtol", type=float, default=NOISE_RTOL_DEFAULT)
    args = ap.parse_args()

    results_dir = args.results_dir.resolve()
    cells = load_cells(
        results_dir, onedim_only=True, nll_tol=args.nll_tol, noise_rtol=args.noise_rtol
    )

    cell_csv = results_dir / "nugget_nll_agreement_cells.csv"
    agg = aggregate_medians(cells)
    agg_csv = results_dir / "nugget_nll_agreement_medians.csv"

    cell_fields = [
        "slug",
        "problem",
        "noise",
        "seed_index",
        "config_id",
        "n_nll",
        "n_nugget",
        "n_exact_nugget",
        "delta_nll_minus_nugget",
        "best_nll",
        "ref_noise",
    ]
    with cell_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cell_fields, extrasaction="ignore")
        w.writeheader()
        for row in sorted(cells, key=lambda r: (r["problem"], r["noise"], r["config_id"], r["seed_index"])):
            w.writerow(row)

    agg_fields = list(agg[0].keys()) if agg else []
    with agg_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=agg_fields)
        w.writeheader()
        w.writerows(agg)

    print(f"cells={len(cells)} -> {cell_csv}")
    print(f"groups={len(agg)} -> {agg_csv}")
    for arm in TABLE_ARMS:
        sub = [r for r in cells if r["config_id"] == arm]
        if not sub:
            continue
        print(
            f"{arm}: median n_nll={statistics.median([r['n_nll'] for r in sub]):.1f} "
            f"median n_nugget={statistics.median([r['n_nugget'] for r in sub]):.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())