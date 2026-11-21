"""Train one Cell (problem × config × seed) with per-restart logging."""

from __future__ import annotations

import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

import defaults
from build_model import build_model
from configs import get_config
from data import load_fold
from failure import summarize_restarts
from grid import Cell
from initializers import initializer_for_policy

_HERE = Path(__file__).resolve().parent
_REG = _HERE.parent / "experiments_regression"
if str(_REG) not in sys.path:
    sys.path.append(str(_REG))


def _noise_from_model(model) -> float | None:
    try:
        if hasattr(model, "likelihood") and hasattr(model.likelihood, "noise"):
            n = model.likelihood.noise
            if torch.is_tensor(n):
                return float(n.detach().mean().cpu().item())
            return float(n)
    except Exception:
        return None
    return None


def _extract_noise(params: dict | None) -> float | None:
    """Pull nugget from FinalParameterStorageCallback-style dicts."""
    if not isinstance(params, dict):
        return None
    # Prefer transformed noise; fall back to 10**raw_noise for log-likelihood.
    for key in ("noise", "Noise", "noise_variance"):
        if key in params and params[key] is not None:
            try:
                val = params[key]
                if isinstance(val, (list, tuple)):
                    return float(val[0])
                return float(val)
            except Exception:
                pass
    raw = params.get("raw_noise")
    if raw is not None:
        try:
            r = float(raw[0]) if isinstance(raw, (list, tuple)) else float(raw)
            # LogGaussianLikelihood: constrained raw is log10 variance.
            if -10.0 <= r <= 2.0:
                return float(10.0 ** r)
        except Exception:
            pass
    for key, val in params.items():
        kl = str(key).lower()
        if "noise" not in kl or val is None:
            continue
        try:
            if isinstance(val, (list, tuple)):
                return float(val[0])
            return float(val)
        except Exception:
            continue
    return None


def _train_gpplus_cell(cell: Cell, fold, out_dir: Path) -> dict[str, Any]:
    from gpplus.training.callbacks import FinalParameterStorageCallback
    from gpplus.utils.train_eval import train_eval_gp

    cfg = get_config(cell.config_id)
    device = defaults.TRAINER_GP_DEVICE
    model = build_model(cfg, fold.X_train, fold.y_train)

    init_cls = initializer_for_policy(cfg.init_policy)
    num_inits = int(cfg.num_inits)

    t0 = time.perf_counter()
    metrics, _y_pred, _std, trainer_info = train_eval_gp(
        model,
        fold.X_test,
        fold.y_test,
        num_epochs=defaults.TRAINER_NUM_EPOCHS,
        seed=cell.run_seed,
        num_inits=num_inits,
        lr=defaults.TRAINER_LR,
        convergence_patience=defaults.TRAINER_CONVERGENCE_PATIENCE,
        min_epochs=defaults.TRAINER_MIN_EPOCHS,
        min_loss_change=defaults.TRAINER_MIN_LOSS_CHANGE,
        optimizer_class=defaults.TRAINER_OPTIMIZER_CLASS or defaults.get_optimizer_class(),
        optimizer_kwargs=defaults.TRAINER_OPTIMIZER_KWARGS,
        initializer_class=init_cls,
        device=device,
        y_train_mean=fold.y_train_mean if defaults.STANDARDIZE_Y else None,
        y_train_std=fold.y_train_std if defaults.STANDARDIZE_Y else None,
        trainer_info=True,
        cholesky_jitter=defaults.TRAINER_CHOLESKY_JITTER,
        callbacks=[FinalParameterStorageCallback(save_file=None, verbose=False)],
        log_lbfgs_inner=False,
        n_jobs=1,
        loss_type="nll",
    )
    wall = time.perf_counter() - t0

    restarts: list[dict[str, Any]] = []
    inits_payload = None
    if isinstance(trainer_info, dict):
        inits_payload = trainer_info.get("inits") or trainer_info.get("stored_params")

    if inits_payload and isinstance(inits_payload, list):
        for i, rec in enumerate(inits_payload):
            loss = rec.get("loss", rec.get("best_loss", rec.get("nll")))
            final_p = rec.get("final_parameters") or rec.get("final") or {}
            init_p = rec.get("initial_parameters") or rec.get("initial") or {}
            noise = _extract_noise(final_p)
            if noise is None and isinstance(metrics, dict):
                # Last resort for selected-best only; leave others null.
                pass
            restarts.append(
                {
                    "init_index": int(rec.get("init", rec.get("run", i + 1))),
                    "nll": float(loss) if loss is not None else None,
                    "noise": noise,
                    "noise_init": _extract_noise(init_p),
                    "psd_ok": True,
                    "rrmse": None,
                    "nis": None,
                }
            )

    best_restart = {
        "init_index": "best",
        "nll": metrics.get("NLL") or metrics.get("nll") or metrics.get("loss"),
        "noise": metrics.get("noise") if "noise" in metrics else _noise_from_model(model),
        "psd_ok": True,
        "rrmse": metrics.get("RRMSE"),
        "nis": metrics.get("NIS"),
        "is_selected_best": True,
    }
    if not restarts:
        restarts = [best_restart]
    else:
        finite = [r for r in restarts if r.get("nll") is not None and math.isfinite(float(r["nll"]))]
        if finite:
            best_i = min(range(len(finite)), key=lambda j: float(finite[j]["nll"]))
            finite[best_i]["rrmse"] = best_restart["rrmse"]
            finite[best_i]["nis"] = best_restart["nis"]
            finite[best_i]["is_selected_best"] = True
            if finite[best_i].get("noise") is None:
                finite[best_i]["noise"] = best_restart["noise"]

    summary = summarize_restarts(restarts)
    summary.update(
        {
            "wall_s": wall,
            "selected_rrmse": best_restart["rrmse"],
            "selected_nis": best_restart["nis"],
            "selected_noise": best_restart["noise"],
            "train_eval_metrics": {k: v for k, v in metrics.items() if _jsonable(v)},
        }
    )
    return {
        "restarts": restarts,
        "summary": summary,
        "trainer_info_keys": list(trainer_info) if isinstance(trainer_info, dict) else None,
    }


def _train_gpytorch_cell(cell: Cell, fold, out_dir: Path) -> dict[str, Any]:
    from gpytorch_train_eval import train_eval_gp_gpytorch_default
    from build_model import ExactGPModel
    import gpytorch

    cfg = get_config(cell.config_id)
    device = defaults.TRAINER_GP_DEVICE
    input_dim = int(fold.X_train.shape[-1])
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    mean = gpytorch.means.ConstantMean()
    covar = gpytorch.kernels.ScaleKernel(
        gpytorch.kernels.RBFKernel(ard_num_dims=input_dim)
    )
    dtype = defaults.DTYPE_GP or defaults.get_dtype_gp()
    model = ExactGPModel(fold.X_train, fold.y_train, likelihood, mean, covar).to(
        dtype=dtype
    )

    t0 = time.perf_counter()
    metrics, _y_pred, _std = train_eval_gp_gpytorch_default(
        model,
        fold.X_test,
        fold.y_test,
        num_epochs=defaults.TRAINER_NUM_EPOCHS,
        seed=cell.run_seed,
        num_inits=cfg.num_inits,
        lr=defaults.TRAINER_LR,
        convergence_patience=defaults.TRAINER_CONVERGENCE_PATIENCE,
        min_loss_change=defaults.TRAINER_MIN_LOSS_CHANGE,
        optimizer_class=defaults.TRAINER_OPTIMIZER_CLASS or defaults.get_optimizer_class(),
        device=device,
        y_train_mean=fold.y_train_mean if defaults.STANDARDIZE_Y else None,
        y_train_std=fold.y_train_std if defaults.STANDARDIZE_Y else None,
        n_jobs=1,
    )
    wall = time.perf_counter() - t0

    restarts: list[dict[str, Any]] = []
    init_restarts = metrics.get("init_restarts") if isinstance(metrics, dict) else None
    if isinstance(init_restarts, list) and init_restarts:
        for r in init_restarts:
            restarts.append(
                {
                    "init_index": r.get("init_index"),
                    "nll": r.get("nll"),
                    "noise": r.get("noise"),
                    "psd_ok": bool(r.get("psd_ok", True)),
                    "rrmse": None,
                    "nis": None,
                }
            )
    else:
        # Fallback if older gpytorch helper without init_restarts.
        restarts = [
            {
                "init_index": "best_of_restarts",
                "nll": metrics.get("NLL") or metrics.get("nll") or metrics.get("loss"),
                "noise": metrics.get("noise"),
                "psd_ok": True,
                "rrmse": metrics.get("RRMSE"),
                "nis": metrics.get("NIS"),
                "is_selected_best": True,
                "note": "init_restarts missing; best-of only.",
            }
        ]

    summary = summarize_restarts(restarts)
    summary["wall_s"] = wall
    summary["selected_rrmse"] = metrics.get("RRMSE")
    summary["selected_nis"] = metrics.get("NIS")
    summary["selected_noise"] = metrics.get("noise")
    summary["train_eval_metrics"] = {
        k: v for k, v in metrics.items() if _jsonable(v) and k != "init_restarts"
    }

    finite = [r for r in restarts if r.get("nll") is not None and math.isfinite(float(r["nll"]))]
    if finite:
        best_i = min(range(len(finite)), key=lambda j: float(finite[j]["nll"]))
        finite[best_i]["rrmse"] = summary["selected_rrmse"]
        finite[best_i]["nis"] = summary["selected_nis"]
        finite[best_i]["is_selected_best"] = True
        if finite[best_i].get("noise") is None:
            finite[best_i]["noise"] = summary["selected_noise"]

    return {"restarts": restarts, "summary": summary, "trainer_info_keys": None}


def _jsonable(v: Any) -> bool:
    return isinstance(v, (str, int, float, bool, type(None), list, dict))


def run_cell(cell: Cell, results_dir: Path | None = None, dry_run: bool = False) -> Path | dict:
    """Run one ablation cell; write JSON under results_dir. Returns path or dry-run dict."""
    cfg = get_config(cell.config_id)
    results_dir = Path(results_dir or defaults.RESULTS_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"{cell.slug()}.json"

    payload = {
        "cell": {
            "problem": cell.problem,
            "dimensions": cell.dimensions,
            "train_size": cell.train_size,
            "n_train": cell.n_train,
            "noise": cell.noise,
            "seed_index": cell.seed_index,
            "run_seed": cell.run_seed,
            "config_id": cell.config_id,
            "config_name": cfg.name,
            "slug": cell.slug(),
        },
        "config": cfg.__dict__,
    }

    if dry_run:
        return payload

    if defaults.WARNINGS_IGNORE:
        import warnings

        warnings.filterwarnings("ignore")

    defaults._resolve_torch_deps()

    fold = load_fold(
        cell.problem, cell.dimensions, cell.train_size, cell.noise, cell.seed_index
    )
    try:
        if cfg.stack == "gpytorch":
            result = _train_gpytorch_cell(cell, fold, results_dir)
        else:
            result = _train_gpplus_cell(cell, fold, results_dir)
        payload.update(result)
        payload["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        payload["status"] = "error"
        payload["error"] = str(exc)
        payload["traceback"] = traceback.format_exc()

    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    jsonl_path = results_dir / "restarts.jsonl"
    restarts = payload.get("restarts") or []
    with jsonl_path.open("a", encoding="utf-8") as jf:
        for r in restarts:
            row = {
                "slug": cell.slug(),
                "problem": cell.problem,
                "dimensions": cell.dimensions,
                "train_size": cell.train_size,
                "n_train": cell.n_train,
                "noise": cell.noise,
                "seed_index": cell.seed_index,
                "config_id": cell.config_id,
                "status": payload.get("status"),
                **{k: v for k, v in r.items() if _jsonable(v)},
            }
            jf.write(json.dumps(row, default=str) + "\n")

    return out_path
