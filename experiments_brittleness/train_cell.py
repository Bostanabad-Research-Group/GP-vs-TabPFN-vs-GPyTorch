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
    """Pull nugget from FinalParameterStorageCallback-style dicts (flat or nested).

    Nested shape from GP+ callback::
        final_parameters["likelihood"]["noise"] / ["raw_noise"]
    """
    if not isinstance(params, dict):
        return None

    def _scalar(val: Any) -> float | None:
        try:
            if val is None:
                return None
            if isinstance(val, (list, tuple)):
                return float(val[0]) if val else None
            if torch.is_tensor(val):
                return float(val.detach().mean().cpu().item())
            return float(val)
        except Exception:
            return None

    # Nested likelihood block first (common GP+ callback layout).
    lik = params.get("likelihood")
    if isinstance(lik, dict):
        got = _extract_noise(lik)
        if got is not None:
            return got

    # Prefer transformed noise.
    for key in ("noise", "Noise", "noise_variance"):
        if key in params and params[key] is not None:
            got = _scalar(params[key])
            if got is not None:
                return got

    raw = params.get("raw_noise")
    if raw is not None:
        r = _scalar(raw)
        if r is not None:
            # LogGaussianLikelihood: constrained raw is log10 variance.
            return float(10.0 ** r)

    # Deep search any nested dict / noise-named key.
    for key, val in params.items():
        if isinstance(val, dict):
            got = _extract_noise(val)
            if got is not None:
                return got
        kl = str(key).lower()
        if "noise" in kl and "raw" not in kl:
            got = _scalar(val)
            if got is not None:
                return got
    return None


def _scalar_list(val: Any) -> list[float] | None:
    if val is None:
        return None
    try:
        if torch.is_tensor(val):
            val = val.detach().cpu().flatten().tolist()
        if isinstance(val, (int, float)):
            return [float(val)]
        if isinstance(val, (list, tuple)):
            out: list[float] = []
            for x in val:
                if x is None:
                    continue
                if torch.is_tensor(x):
                    out.append(float(x.detach().cpu().item()))
                else:
                    out.append(float(x))
            return out or None
    except (TypeError, ValueError):
        return None
    return None


def _extract_outputscale(params: dict | None) -> tuple[float | None, float | None]:
    """Return (constrained outputscale, raw_outputscale) from flat or nested callback dicts."""
    if not isinstance(params, dict):
        return None, None

    def _one(key: str) -> float | None:
        if key not in params or params[key] is None:
            return None
        lst = _scalar_list(params[key])
        return lst[0] if lst else None

    out = _one("outputscale")
    raw = _one("raw_outputscale")
    if out is not None or raw is not None:
        return out, raw

    cov = params.get("covar_module")
    if isinstance(cov, dict):
        out = _one_from_nested(cov, "outputscale")
        raw = _one_from_nested(cov, "raw_outputscale")
        if out is not None or raw is not None:
            return out, raw

    for val in params.values():
        if isinstance(val, dict):
            o, r = _extract_outputscale(val)
            if o is not None or r is not None:
                return o, r
    return None, None


def _one_from_nested(d: dict, key: str) -> float | None:
    if key in d and d[key] is not None:
        lst = _scalar_list(d[key])
        return lst[0] if lst else None
    return None


def _extract_lengthscales(params: dict | None) -> tuple[list[float] | None, list[float] | None]:
    """Return (constrained lengthscales, raw_lengthscales) from flat or nested trees."""
    if not isinstance(params, dict):
        return None, None

    ls = _scalar_list(params.get("lengthscales"))
    raw_ls = _scalar_list(params.get("raw_lengthscales"))
    if ls is not None or raw_ls is not None:
        return ls, raw_ls

    for key in ("lengthscale", "raw_lengthscale"):
        if key in params and params[key] is not None:
            one = _scalar_list(params[key])
            if one:
                if key.startswith("raw"):
                    raw_ls = one
                else:
                    ls = one

    cov = params.get("covar_module")
    if isinstance(cov, dict):
        bk = cov.get("base_kernel")
        if isinstance(bk, dict):
            cls, raw = _extract_lengthscales(bk)
            ls = ls or cls
            raw_ls = raw_ls or raw
        bases = cov.get("base_kernels")
        if isinstance(bases, list):
            merged_ls: list[float] = []
            merged_raw: list[float] = []
            for b in bases:
                if not isinstance(b, dict):
                    continue
                cls, raw = _extract_lengthscales(b)
                if cls:
                    merged_ls.extend(cls)
                if raw:
                    merged_raw.extend(raw)
            if merged_ls:
                ls = ls or merged_ls
            if merged_raw:
                raw_ls = raw_ls or merged_raw

    if ls is not None or raw_ls is not None:
        return ls, raw_ls

    for val in params.values():
        if isinstance(val, dict):
            cls, raw = _extract_lengthscales(val)
            if cls is not None or raw is not None:
                return cls, raw
    return None, None


def _hyper_snapshot(params: dict | None, prefix: str) -> dict[str, Any]:
    """Project init/final params into compact restart-row hyper fields."""
    out: dict[str, Any] = {}
    outscale, raw_out = _extract_outputscale(params)
    ls, raw_ls = _extract_lengthscales(params)
    if outscale is not None:
        out[f"outputscale{prefix}"] = outscale
    if raw_out is not None:
        out[f"raw_outputscale{prefix}"] = raw_out
    if ls is not None:
        out[f"lengthscales{prefix}"] = ls
        for i, v in enumerate(ls):
            out[f"cont_lengthscale_{i}{prefix}"] = v
    if raw_ls is not None:
        out[f"raw_lengthscales{prefix}"] = raw_ls
    return out


def _write_trainer_analysis_sidecar(
    results_dir: Path, slug: str, num_inits: int, trainer_info: dict[str, Any] | None
) -> Path | None:
    if not isinstance(trainer_info, dict):
        return None
    sidecar = results_dir / f"{slug}_GP_Trainer_Analysis.json"
    payload = {
        "title": slug,
        "num_runs": 1,
        "num_inits_per_run": int(num_inits),
        "trainer_info": {"run_1": trainer_info},
    }
    sidecar.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return sidecar


def _is_onedim_cell(cell: Cell) -> bool:
    return int(cell.dimensions) == 1


def _loss_curve_from_inner(inner: Any) -> list[dict[str, Any]]:
    """Normalize lbfgs_inner_metrics / loss_curve to [{iter, loss}, ...]."""
    if not inner:
        return []
    out: list[dict[str, Any]] = []
    if isinstance(inner, list):
        for i, rec in enumerate(inner):
            if isinstance(rec, dict):
                it = rec.get("iter", rec.get("iteration", rec.get("n_iter", i + 1)))
                loss = rec.get("loss", rec.get("nll", rec.get("best_loss")))
            else:
                it, loss = i + 1, rec
            try:
                out.append({"iter": int(it), "loss": float(loss)})
            except (TypeError, ValueError):
                continue
    return out


def _train_gpplus_cell(cell: Cell, fold, out_dir: Path) -> dict[str, Any]:
    from gpplus.training.callbacks import FinalParameterStorageCallback
    from gpplus.utils.train_eval import train_eval_gp

    cfg = get_config(cell.config_id)
    device = defaults.TRAINER_GP_DEVICE
    model = build_model(cfg, fold.X_train, fold.y_train)

    init_cls = initializer_for_policy(cfg.init_policy)
    num_inits = int(cfg.num_inits)
    # Fig.1 1D: keep per-iter loss for loss-vs-iter plots.
    want_loss_curve = _is_onedim_cell(cell)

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
        y_train_mean=fold.y_train_mean,
        y_train_std=fold.y_train_std,
        trainer_info=True,
        cholesky_jitter=defaults.TRAINER_CHOLESKY_JITTER,
        callbacks=[FinalParameterStorageCallback(save_file=None, verbose=False)],
        log_lbfgs_inner=want_loss_curve,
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
            curve = _loss_curve_from_inner(rec.get("lbfgs_inner_metrics"))
            best_iter = rec.get("best_iter")
            n_iters = (
                int(best_iter)
                if best_iter is not None
                else (len(curve) if curve else None)
            )
            row: dict[str, Any] = {
                "init_index": int(rec.get("init", rec.get("run", i + 1))),
                "nll": float(loss) if loss is not None else None,
                "noise": noise,
                "noise_init": _extract_noise(init_p),
                "psd_ok": True,
                "rrmse": None,
                "nis": None,
                "best_iter": best_iter,
                "n_iters": n_iters,
            }
            row.update(_hyper_snapshot(final_p, ""))
            row.update(_hyper_snapshot(init_p, "_init"))
            if want_loss_curve and curve:
                row["loss_curve"] = curve
            restarts.append(row)

    best_restart = {
        "init_index": "best",
        "nll": metrics.get("NLL") or metrics.get("nll") or metrics.get("loss"),
        "noise": metrics.get("noise") if "noise" in metrics else _noise_from_model(model),
        "psd_ok": True,
        "rrmse": metrics.get("RRMSE"),
        "nis": metrics.get("NIS"),
        "is_selected_best": True,
        "best_iter": metrics.get("best_iter"),
        "n_iters": metrics.get("best_iter"),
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

    selected_n_iters = None
    for r in restarts:
        if r.get("is_selected_best"):
            selected_n_iters = r.get("n_iters") or r.get("best_iter")
            break
    if selected_n_iters is None:
        selected_n_iters = metrics.get("best_iter")

    summary = summarize_restarts(restarts)
    summary.update(
        {
            "wall_s": wall,
            "selected_rrmse": best_restart["rrmse"],
            "selected_nis": best_restart["nis"],
            "selected_noise": best_restart["noise"],
            "selected_crps": metrics.get("CRPS"),
            "selected_ncrps": metrics.get("NCRPS"),
            "selected_nll": best_restart["nll"],
            "selected_n_iters": selected_n_iters,
            "selected_best_iter": metrics.get("best_iter"),
            "train_eval_metrics": {k: v for k, v in metrics.items() if _jsonable(v)},
        }
    )
    return {
        "restarts": restarts,
        "summary": summary,
        "trainer_info_keys": list(trainer_info) if isinstance(trainer_info, dict) else None,
        "trainer_info": trainer_info if isinstance(trainer_info, dict) else None,
        "num_inits": num_inits,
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
        y_train_mean=fold.y_train_mean,
        y_train_std=fold.y_train_std,
        n_jobs=1,
    )
    wall = time.perf_counter() - t0

    want_loss_curve = _is_onedim_cell(cell)
    restarts: list[dict[str, Any]] = []
    init_restarts = metrics.get("init_restarts") if isinstance(metrics, dict) else None
    if isinstance(init_restarts, list) and init_restarts:
        for r in init_restarts:
            row: dict[str, Any] = {
                "init_index": r.get("init_index"),
                "nll": r.get("nll"),
                "noise": r.get("noise"),
                "psd_ok": bool(r.get("psd_ok", True)),
                "rrmse": None,
                "nis": None,
                "best_iter": r.get("best_iter"),
                "n_iters": r.get("n_iters") or r.get("best_iter"),
            }
            if want_loss_curve and r.get("loss_curve"):
                row["loss_curve"] = r.get("loss_curve")
            restarts.append(row)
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
                "best_iter": metrics.get("best_iter"),
                "n_iters": metrics.get("best_iter"),
                "note": "init_restarts missing; best-of only.",
            }
        ]

    summary = summarize_restarts(restarts)
    summary["wall_s"] = wall
    summary["selected_rrmse"] = metrics.get("RRMSE")
    summary["selected_nis"] = metrics.get("NIS")
    summary["selected_noise"] = metrics.get("noise")
    summary["selected_crps"] = metrics.get("CRPS")
    summary["selected_ncrps"] = metrics.get("NCRPS")
    summary["selected_nll"] = metrics.get("NLL") or metrics.get("nll") or metrics.get("loss")
    summary["selected_n_iters"] = metrics.get("best_iter")
    summary["selected_best_iter"] = metrics.get("best_iter")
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
        if finite[best_i].get("n_iters") is not None:
            summary["selected_n_iters"] = finite[best_i]["n_iters"]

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
            "preprocess_id": cell.preprocess_id or "",
            "slug": cell.slug(),
        },
        "config": cfg.__dict__,
        "design": "add_from_gpytorch",
    }

    if dry_run:
        return payload

    if defaults.WARNINGS_IGNORE:
        import warnings

        warnings.filterwarnings("ignore")

    defaults._resolve_torch_deps()

    fold = load_fold(
        cell.problem,
        cell.dimensions,
        cell.train_size,
        cell.noise,
        cell.seed_index,
        preprocess_id=cell.preprocess_id or None,
    )
    payload["cell"]["x_scaler"] = getattr(fold, "x_scaler", "")
    payload["cell"]["y_scaler"] = getattr(fold, "y_scaler", "")
    try:
        if cfg.stack == "gpytorch":
            result = _train_gpytorch_cell(cell, fold, results_dir)
        else:
            result = _train_gpplus_cell(cell, fold, results_dir)
        payload.update(result)
        ti = result.get("trainer_info")
        if ti is not None and cfg.stack != "gpytorch":
            sidecar = _write_trainer_analysis_sidecar(
                results_dir, cell.slug(), int(result.get("num_inits") or cfg.num_inits), ti
            )
            if sidecar is not None:
                payload["trainer_analysis_path"] = str(sidecar.name)
        # trainer_info body is large; sidecar holds full inits — drop from cell JSON.
        payload.pop("trainer_info", None)
        payload.pop("num_inits", None)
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
