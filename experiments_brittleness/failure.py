"""Failure definitions and per-restart metric helpers (design §4)."""

from __future__ import annotations

import math
from typing import Any

import defaults


def is_opt_fail(restart: dict[str, Any]) -> bool:
    """Binary optimization failure: non-finite NLL, PSD fail, or degenerate noise."""
    nll = restart.get("nll")
    if nll is None or not math.isfinite(float(nll)):
        return True
    if restart.get("psd_ok") is False:
        return True
    noise = restart.get("noise")
    if noise is not None:
        try:
            if float(noise) < defaults.DEGENERATE_NOISE:
                return True
        except (TypeError, ValueError):
            return True
    if restart.get("degenerate_noise"):
        return True
    return False


def is_quality_fail(restart: dict[str, Any], b_median_rrmse: float | None) -> bool:
    if b_median_rrmse is None:
        return False
    rrmse = restart.get("rrmse")
    if rrmse is None or not math.isfinite(float(rrmse)):
        return True
    return float(rrmse) > defaults.QUALITY_FAIL_RRMSE_MULT * float(b_median_rrmse)


def summarize_restarts(restarts: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate %fail, nugget IQR, best RRMSE, best-vs-median RRMSE."""
    import numpy as np

    n = len(restarts)
    fails = [is_opt_fail(r) for r in restarts]
    n_fail = int(sum(fails))
    pct_fail = 100.0 * n_fail / n if n else float("nan")

    ok = [r for r, f in zip(restarts, fails) if not f]
    noises = [float(r["noise"]) for r in ok if r.get("noise") is not None]
    nlls = [float(r["nll"]) for r in ok if r.get("nll") is not None]

    def _iqr(vals: list[float]) -> float | None:
        if len(vals) < 2:
            return None
        q75, q25 = np.percentile(vals, [75, 25])
        return float(q75 - q25)

    # Best / median by NLL among successful; fall back to all if none succeeded
    pool = ok if ok else restarts
    ranked = sorted(
        pool,
        key=lambda r: float(r["nll"]) if r.get("nll") is not None and math.isfinite(float(r["nll"])) else float("inf"),
    )
    best = ranked[0] if ranked else None
    mid = ranked[len(ranked) // 2] if ranked else None

    return {
        "n_restarts": n,
        "pct_fail": pct_fail,
        "n_fail": n_fail,
        "nugget_iqr": _iqr(noises),
        "nll_iqr": _iqr(nlls),
        "rrmse_best": None if best is None else best.get("rrmse"),
        "nis_best": None if best is None else best.get("nis"),
        "rrmse_median_nll": None if mid is None else mid.get("rrmse"),
        "best_init_index": None if best is None else best.get("init_index"),
        "best_nll": None if best is None else best.get("nll"),
        "noise_init_iqr": _iqr(
            [float(r["noise_init"]) for r in restarts if r.get("noise_init") is not None]
        ),
    }
