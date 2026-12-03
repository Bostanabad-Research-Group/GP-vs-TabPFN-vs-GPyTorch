#!/usr/bin/env python3
"""Audit NLL ties vs learned-hyper agreement across 16 inits (one results directory)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def _finite(x: Any) -> float | None:
    try:
        if x is None:
            return None
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _noise_vec(r: dict) -> float | None:
    return _finite(r.get("noise"))


def _outscale_vec(r: dict) -> float | None:
    v = _finite(r.get("outputscale"))
    if v is not None:
        return v
    return _finite(r.get("raw_outputscale"))


def _lengthscale_vec(r: dict) -> list[float]:
    ls = r.get("lengthscales")
    if isinstance(ls, list) and ls:
        return [_finite(x) for x in ls if _finite(x) is not None]  # type: ignore[misc]
    raw = r.get("raw_lengthscales")
    if isinstance(raw, list) and raw:
        return [_finite(x) for x in raw if _finite(x) is not None]  # type: ignore[misc]
    out: list[float] = []
    i = 0
    while True:
        key = f"cont_lengthscale_{i}"
        if key not in r:
            break
        v = _finite(r.get(key))
        if v is None:
            break
        out.append(v)
        i += 1
    return out


def _log_vec_match(
    a: list[float], b: list[float], *, log_atol: float, log_rtol: float
) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x is None or y is None:
            return False
        if abs(x - y) > log_atol and abs(x - y) > log_rtol * max(abs(x), abs(y), 1e-12):
            return False
    return True


def _theta_match(
    r: dict,
    best: dict,
    *,
    log_atol: float,
    log_rtol: float,
) -> bool:
    n0, n1 = _noise_vec(r), _noise_vec(best)
    if n0 is None or n1 is None:
        return False
    if abs(n0 - n1) > log_atol and abs(n0 - n1) > log_rtol * max(n0, n1, 1e-12):
        return False
    o0, o1 = _outscale_vec(r), _outscale_vec(best)
    if o0 is None or o1 is None:
        return False
    if abs(o0 - o1) > log_atol and abs(o0 - o1) > log_rtol * max(abs(o0), abs(o1), 1e-12):
        return False
    ls0, ls1 = _lengthscale_vec(r), _lengthscale_vec(best)
    if not ls0 or not ls1:
        return False
    return _log_vec_match(ls0, ls1, log_atol=log_atol, log_rtol=log_rtol)


def analyze_cell(data: dict, *, nll_tol: float, log_atol: float, log_rtol: float) -> dict:
    cell = data.get("cell") or {}
    restarts = [r for r in (data.get("restarts") or []) if isinstance(r, dict)]
    finite_nll = [
        r for r in restarts if _finite(r.get("nll")) is not None and r.get("init_index") != "best"
    ]
    if not finite_nll:
        return {
            "slug": cell.get("slug"),
            "status": data.get("status"),
            "n_restarts": 0,
            "n_nll_tied": 0,
            "n_theta_match_best": 0,
            "best_nll": None,
            "note": "no finite restarts",
        }

    best_nll = min(_finite(r["nll"]) for r in finite_nll)  # type: ignore[index]
    tied = [r for r in finite_nll if abs(_finite(r["nll"]) - best_nll) <= nll_tol]  # type: ignore[operator]
    best_theta = min(tied, key=lambda r: int(r.get("init_index", 0)))
    theta_match = sum(
        1 for r in finite_nll if _theta_match(r, best_theta, log_atol=log_atol, log_rtol=log_rtol)
    )
    return {
        "slug": cell.get("slug"),
        "problem": cell.get("problem"),
        "dimensions": cell.get("dimensions"),
        "train_size": cell.get("train_size"),
        "noise": cell.get("noise"),
        "seed_index": cell.get("seed_index"),
        "config_id": cell.get("config_id"),
        "status": data.get("status"),
        "n_restarts": len(finite_nll),
        "n_nll_tied": len(tied),
        "n_theta_match_best": theta_match,
        "best_nll": best_nll,
        "nll_tied_but_theta_split": len(tied) > 1 and theta_match < len(tied),
        "all_nll_tied_theta_split": len(tied) == len(finite_nll) and theta_match < len(finite_nll),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="NLL ties vs hyper θ agreement (16-inits).")
    p.add_argument("results_dir", type=Path, help="Directory with per-cell JSON")
    p.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="Summary CSV (default: <results_dir>/init_agreement_summary.csv)",
    )
    p.add_argument("--nll-tol", type=float, default=0.001, help="NLL tie tolerance")
    p.add_argument(
        "--log-atol",
        type=float,
        default=1e-3,
        help="L∞ tolerance on log-scale hypers (noise, outputscale, lengthscales)",
    )
    p.add_argument("--log-rtol", type=float, default=1e-3, help="Relative tolerance on log scales")
    p.add_argument("--config", type=str, default=None, help="Filter cfg id (e.g. LS)")
    p.add_argument("--showcase", type=int, default=8, help="Print top showcase rows to stdout")
    args = p.parse_args()

    results_dir = args.results_dir.resolve()
    paths = sorted(results_dir.glob("*.json"))
    paths = [p for p in paths if not p.name.endswith("_GP_Trainer_Analysis.json")]

    rows: list[dict] = []
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if args.config and (data.get("cell") or {}).get("config_id") != args.config.upper():
            continue
        if data.get("status") != "ok":
            continue
        rows.append(analyze_cell(data, nll_tol=args.nll_tol, log_atol=args.log_atol, log_rtol=args.log_rtol))

    out_csv = args.out_csv or (results_dir / "init_agreement_summary.csv")
    fieldnames = [
        "slug",
        "problem",
        "dimensions",
        "train_size",
        "noise",
        "seed_index",
        "config_id",
        "n_restarts",
        "n_nll_tied",
        "n_theta_match_best",
        "best_nll",
        "nll_tied_but_theta_split",
        "all_nll_tied_theta_split",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)

    print(f"Wrote {len(rows)} rows -> {out_csv}")

    showcase = sorted(
        [r for r in rows if r.get("nll_tied_but_theta_split") or r.get("all_nll_tied_theta_split")],
        key=lambda r: (-int(r.get("n_nll_tied") or 0), int(r.get("n_theta_match_best") or 0)),
    )[: args.showcase]
    if showcase:
        print("\nShowcase (NLL tied but θ differs):")
        for r in showcase:
            print(
                f"  {r.get('slug')}: nll_tied={r.get('n_nll_tied')}/16 "
                f"theta_match={r.get('n_theta_match_best')}/16 best_nll={r.get('best_nll')}"
            )
    else:
        print("\nNo showcase rows (no NLL ties with θ split under filters).")

    agg_tied16 = sum(1 for r in rows if r.get("n_nll_tied") == 16)
    agg_theta16 = sum(1 for r in rows if r.get("n_theta_match_best") == 16)
    print(f"\nAggregate: nll_tied_16={agg_tied16}/{len(rows)} theta_match_16={agg_theta16}/{len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())