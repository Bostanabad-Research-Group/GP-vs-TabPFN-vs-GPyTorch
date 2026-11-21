"""Weakly informative MAP priors for GP+ log10-constrained hypers.

These are the primary MAP priors for the careful-MLE stack comparison.
They are **not** fitted from regression MLE results (not oracle / circular).

GP+ SoftClamp params live in log10 space:
  - lengthscale  SoftClamp[-6, 3]
  - outputscale  SoftClamp[-5, 4]
  - noise        SoftClamp[-7, -1]  (log10 variance; actual σ² = 10^raw)

NormalPrior on log10 θ is the stack-native analogue of a LogNormal on 10^θ.
ExactMarginalLogLikelihood adds these prior log-probs automatically → MAP.
"""

from __future__ import annotations

from typing import Any

from gpytorch.priors import NormalPrior

# --- exact prior specs (document in README / verdict) ---
# lengthscale (log10): N(0, 1) → weakly informative around scale factor 1
LENGTHSCALE_PRIOR_LOC = 0.0
LENGTHSCALE_PRIOR_SCALE = 1.0
# outputscale (log10): N(0, 1) → weakly informative around multiplicative scale 1
OUTPUTSCALE_PRIOR_LOC = 0.0
OUTPUTSCALE_PRIOR_SCALE = 1.0
# noise (log10 variance): N(-4, 1.5) → mass mostly inside SoftClamp [-7, -1]
NOISE_PRIOR_LOC = -4.0
NOISE_PRIOR_SCALE = 1.5

PRIOR_SPEC: dict[str, Any] = {
    "lengthscale_log10": {
        "family": "NormalPrior",
        "loc": LENGTHSCALE_PRIOR_LOC,
        "scale": LENGTHSCALE_PRIOR_SCALE,
        "space": "log10 constrained lengthscale (GP+ SoftClamp)",
    },
    "outputscale_log10": {
        "family": "NormalPrior",
        "loc": OUTPUTSCALE_PRIOR_LOC,
        "scale": OUTPUTSCALE_PRIOR_SCALE,
        "space": "log10 constrained outputscale (GP+ SoftClamp)",
    },
    "noise_log10": {
        "family": "NormalPrior",
        "loc": NOISE_PRIOR_LOC,
        "scale": NOISE_PRIOR_SCALE,
        "space": "log10 constrained noise variance (LogGaussianLikelihood SoftClamp)",
    },
    "notes": (
        "Weakly informative; not oracle-matched to fitted MLE hypers. "
        "MAP objective = ExactMarginalLogLikelihood with these priors registered."
    ),
}


def _has_prior(module, prior_name: str) -> bool:
    priors = getattr(module, "_priors", None)
    return isinstance(priors, dict) and prior_name in priors


def apply_weak_map_priors(model) -> dict[str, Any]:
    """Register weakly informative NormalPriors on log10 hypers in-place.

    Idempotent: skips names that are already registered on a module.
    Covers plain LogScale(Gaussian/PE), MF LogScale(MVMF), and noise likelihood.
    """
    length_prior = NormalPrior(LENGTHSCALE_PRIOR_LOC, LENGTHSCALE_PRIOR_SCALE)
    out_prior = NormalPrior(OUTPUTSCALE_PRIOR_LOC, OUTPUTSCALE_PRIOR_SCALE)
    noise_prior = NormalPrior(NOISE_PRIOR_LOC, NOISE_PRIOR_SCALE)

    registered: list[str] = []

    # Noise (LogGaussianLikelihood / GaussianLikelihood noise_covar)
    lik = getattr(model, "likelihood", None)
    noise_covar = getattr(lik, "noise_covar", None) if lik is not None else None
    if noise_covar is not None and hasattr(noise_covar, "_noise_param"):
        if not _has_prior(noise_covar, "noise_prior"):
            noise_covar.register_prior(
                "noise_prior",
                noise_prior,
                noise_covar._noise_param,
                noise_covar._noise_closure,
            )
            registered.append("likelihood.noise_covar.noise_prior")

    # Walk modules for outputscale / lengthscale hooks used by GP+ kernels
    for mod_name, mod in model.named_modules():
        if hasattr(mod, "_outputscale_param") and hasattr(mod, "_outputscale_closure"):
            if not _has_prior(mod, "outputscale_prior"):
                mod.register_prior(
                    "outputscale_prior",
                    out_prior,
                    mod._outputscale_param,
                    mod._outputscale_closure,
                )
                registered.append(f"{mod_name or 'root'}.outputscale_prior")

        if getattr(mod, "has_lengthscale", False) and hasattr(mod, "_lengthscale_param"):
            if not _has_prior(mod, "lengthscale_prior"):
                mod.register_prior(
                    "lengthscale_prior",
                    length_prior,
                    mod._lengthscale_param,
                    mod._lengthscale_closure,
                )
                registered.append(f"{mod_name or 'root'}.lengthscale_prior")

    return {"registered": registered, "prior_spec": PRIOR_SPEC}
