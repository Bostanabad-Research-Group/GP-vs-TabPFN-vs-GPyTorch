"""G0 vs P, G0 vs L, and G0+L+P training-loss vs L-BFGS iteration.

Reads saved fullbench restarts and curves already cached beside an earlier
pair. Plots init 1 on seed index 0 (run_seed 42), the first of the 16 draws.

If a curve is still missing, retrains that arm only, one init, and only for
the five Figure 1 problems (N=20, sigma 0, 0.002, 0.08) and for wing and
ackley at their Section 4.3 N and sigma pairs. A retrain is not started
while a Rosenbrock suite is running. Retrained curves are cached next to
the figure so a later run does not train again. The fullbench JSON is not
modified.

    python loss_iter_plots.py --pair g0-p
    python loss_iter_plots.py --pair g0-l
    python loss_iter_plots.py --pair g0-l-p
    python loss_iter_plots.py --pair g0-l-ls-s-p
    python loss_iter_plots.py --pair g0-l-ls-p
    python loss_iter_plots.py --pair g0-l-mean

Multi-D G0/L/LS/P iteration loss (same cells as plot_multid_box_violin.py, sigma 0.002 and 0.08):

    python loss_iter_plots.py --pair g0-l-ls-p --multid-only
    python loss_iter_plots.py --pair g0-l --multid-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
BRIT = ROOT / "experiments_brittleness"
RESULTS = BRIT / "results"
ONEDIM_DIR = RESULTS / "onedim_fullbench_20261123_165005"
MULTID_DIR = RESULTS / "multid_fullbench_20261123_165005"
INIT_INDEX = 1
SEED_INDEX = 0
COLORS = {
    "G0": "#4C78A8",
    "L": "#B279A2",
    "LS": "#E45756",
    "S": "#F58518",
    "P": "#54A24B",
}
FIVE_LINESTYLES = {
    "G0": "-",
    "L": "--",
    "LS": ":",
    "S": "-.",
    "P": "-",
}

PAIRS = {
    "g0-p": {
        "arms": ("G0", "P"),
        "slug": "g0_p",
        "onedim": BRIT / "plots_onedim_ablation" / "figures" / "iter_loss_g0_p",
        "multid": BRIT / "plots_multid_ablation" / "figures" / "iter_loss_g0_p",
    },
    "g0-l": {
        "arms": ("G0", "L"),
        "slug": "g0_l",
        "onedim": BRIT / "plots_onedim_ablation" / "figures" / "iter_loss_g0_l",
        "multid": BRIT / "plots_multid_ablation" / "figures" / "iter_loss_g0_l",
    },
    "g0-l-p": {
        "arms": ("G0", "L", "P"),
        "slug": "g0_l_p",
        "onedim": BRIT / "plots_onedim_ablation" / "figures" / "iter_loss_g0_l_p",
        "multid": BRIT / "plots_multid_ablation" / "figures" / "iter_loss_g0_l_p",
    },
    "g0-l-ls-p": {
        "arms": ("G0", "L", "LS", "P"),
        "slug": "g0_l_ls_p",
        "onedim": None,
        "multid": BRIT / "plots_multid_ablation" / "figures" / "iter_loss_g0_l_ls_p",
    },
    "g0-l-ls-s-p": {
        "arms": ("G0", "L", "LS", "S", "P"),
        "slug": "g0_l_ls_s_p",
        "onedim": BRIT / "plots_onedim_ablation" / "figures" / "iter_loss_g0_l_ls_s_p",
        "multid": None,
    },
}

FOUR_ARM_LINESTYLES = {
    "G0": "-",
    "L": "--",
    "LS": ":",
    "P": "-",
}

_ITER_LOSS_FOLDER_GUARD = {
    "iter_loss_g0_l",
    "iter_loss_g0_p",
    "iter_loss_g0_l_p",
    "iter_loss_g0_l_mean",
    "iter_loss_g0_l2",
    "iter_loss_g0_l_mean2",
    "iter_loss_g0_l_mean3",
    "iter_loss_g0_l_mean4",
    "iter_loss_g0_l_mean5",
    "iter_loss_g0_l_ls_s_p",
    "box_violin_G0_L_LS_P",
}

ONEDIM_PROBLEMS = (
    "chirp",
    "damped_sine",
    "discontinuity",
    "localized_bump",
    "triangle_wave",
)
ONEDIM_NOISES = (0.0, 0.002, 0.08)
SECTION_43_NOISES = (0.002, 0.08)


def _noise_ok(noise: float, allowed: tuple[float, ...]) -> bool:
    return any(abs(float(noise) - item) < 1e-12 for item in allowed)


def retrain_allowed(problem: str, dim: int, n_train: int, noise: float) -> bool:
    """Cells this script may train when the saved curve is missing."""
    if (
        problem in ONEDIM_PROBLEMS
        and int(dim) == 1
        and int(n_train) == 20
        and _noise_ok(noise, ONEDIM_NOISES)
    ):
        return True
    if int(dim) > 1 and _noise_ok(noise, SECTION_43_NOISES):
        return True
    return False


def _assert_iter_loss_out(path: Path, allowed_folder: str) -> None:
    parts = set(path.parts)
    if allowed_folder not in parts:
        raise RuntimeError(f"refusing to write outside {allowed_folder}: {path}")
    if parts & _ITER_LOSS_FOLDER_GUARD - {allowed_folder}:
        raise RuntimeError(f"refusing to write an existing plot folder: {path}")


def _points(curve) -> list[tuple[int, float]]:
    points = []
    if not isinstance(curve, list):
        return points
    for i, item in enumerate(curve):
        if isinstance(item, dict):
            raw_loss = item.get("loss")
            raw_iter = item.get(
                "iter",
                item.get("lbfgs_iter", item.get("iteration", i + 1)),
            )
        else:
            raw_loss, raw_iter = item, i + 1
        try:
            loss = float(raw_loss)
            step = int(raw_iter)
        except (TypeError, ValueError):
            continue
        points.append((step, loss))
    return points


def curve_from_payload(payload: dict, init_index: int = INIT_INDEX) -> list[tuple[int, float]]:
    for restart in payload.get("restarts") or []:
        try:
            index = int(restart.get("init_index"))
        except (TypeError, ValueError):
            continue
        if index != init_index:
            continue
        return _points(restart.get("loss_curve"))
    return []


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _index_seed0(folder: Path, arms: tuple[str, ...]) -> dict[tuple, dict[str, Path]]:
    """(problem, dim, n_train, noise) -> {arm: path} for seed 0."""
    found: dict[tuple, dict[str, Path]] = {}
    if not folder.is_dir():
        return found
    for path in folder.glob(f"*_seed{SEED_INDEX}_cfg*.json"):
        if path.name.startswith("_"):
            continue
        payload = _load(path)
        cell = payload.get("cell") or {}
        if int(cell.get("seed_index", -1)) != SEED_INDEX:
            continue
        config_id = cell.get("config_id")
        if config_id not in arms:
            continue
        key = (
            str(cell.get("problem")),
            int(cell.get("dimensions")),
            int(cell.get("n_train") or cell.get("train_size")),
            float(cell.get("noise")),
        )
        found.setdefault(key, {})[config_id] = path
    return found


def _noise_tag(noise: float) -> str:
    if abs(noise) < 1e-15:
        return "sigma0"
    return "sigma" + format(noise, "g").replace(".", "p")


def _stem(problem: str, dim: int, n_train: int, noise: float, slug: str) -> str:
    return (
        f"{problem}_D{dim}_N{n_train}_{_noise_tag(noise)}"
        f"_init{INIT_INDEX}_seed{SEED_INDEX}_{slug}"
    )


def _cache_path(out_dir: Path, stem: str) -> Path:
    return out_dir / f"{stem}_curves.json"


def _curve_from_pair_cache(
    problem: str,
    dim: int,
    n_train: int,
    noise: float,
    arm: str,
    grid: str,
) -> list[tuple[int, float]]:
    """Read one arm from a curve cache. Does not write those folders."""
    for spec in PAIRS.values():
        if arm not in spec["arms"]:
            continue
        out_root = spec.get(grid)
        if out_root is None:
            continue
        path = _cache_path(out_root, _stem(problem, dim, n_train, noise, spec["slug"]))
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        points = _points((payload.get("curves") or {}).get(arm))
        if points:
            return points
    return []


_ROSENBROCK_BUSY: bool | None = None


def _rosenbrock_training_running() -> bool:
    """True when a Rosenbrock suite process is already training."""
    global _ROSENBROCK_BUSY
    if _ROSENBROCK_BUSY is not None:
        return _ROSENBROCK_BUSY
    try:
        import subprocess

        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_Process -Filter \"ProcessId=18240\" "
                "| Select-Object -ExpandProperty CommandLine",
            ],
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        _ROSENBROCK_BUSY = True
        return True
    text = out.lower()
    _ROSENBROCK_BUSY = "run_suite.py" in text and "rosenbrock" in text
    return _ROSENBROCK_BUSY


def _read_cache(path: Path, arms: tuple[str, ...]) -> dict[str, list[tuple[int, float]]] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    curves = {}
    for arm in arms:
        points = _points((payload.get("curves") or {}).get(arm))
        if not points:
            return None
        curves[arm] = points
    return curves


def _write_cache(
    path: Path,
    curves: dict[str, list[tuple[int, float]]],
    arms: tuple[str, ...],
    source: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "init_index": INIT_INDEX,
        "seed_index": SEED_INDEX,
        "source": source,
        "curves": {
            arm: [{"iter": step, "loss": loss} for step, loss in curves[arm]]
            for arm in arms
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class MatchedG0LogInit:
    """Set L's log10 lengthscale and outputscale to log10 of G0's positive values."""

    def __init__(self, num_runs, seed=None, g0_lengthscale=None, g0_outputscale=None):
        self.g0_lengthscale = g0_lengthscale
        self.g0_outputscale = g0_outputscale

    def setup(self, model):
        return None

    def initialize(self, model, run_index: int = 0):
        import torch

        with torch.no_grad():
            kernel = model.covar_module.base_kernel
            length = torch.as_tensor(
                self.g0_lengthscale,
                dtype=kernel.raw_lengthscale.dtype,
                device=kernel.raw_lengthscale.device,
            )
            scale = torch.as_tensor(
                self.g0_outputscale,
                dtype=model.covar_module.raw_outputscale.dtype,
                device=model.covar_module.raw_outputscale.device,
            )
            kernel.lengthscale = torch.log10(length)
            model.covar_module.outputscale = torch.log10(scale)
        return model


def _fit_one(
    problem: str,
    dim: int,
    n_train: int,
    noise: float,
    config_id: str,
    seed_index: int = SEED_INDEX,
    match_g0: bool = False,
):
    """One init at one seed index. Does not write the fullbench JSON."""
    import defaults
    from build_model import ExactGPModel, build_model
    from configs import get_config
    from data import load_fold
    from grid import Cell
    from initializers import initializer_for_policy
    train_size = int(n_train // dim) if dim else int(n_train)
    cell = Cell(
        problem=problem,
        dimensions=int(dim),
        train_size=train_size,
        noise=float(noise),
        seed_index=int(seed_index),
        config_id=config_id,
    )
    if defaults.WARNINGS_IGNORE:
        import warnings

        warnings.filterwarnings("ignore")
    defaults._resolve_torch_deps()
    fold = load_fold(problem, int(dim), train_size, float(noise), int(seed_index))
    cfg = get_config(config_id)
    print(
        f"  retrain {config_id} {problem} D={dim} N={n_train} sigma={noise:g} "
        f"init {INIT_INDEX} seed {int(seed_index)}",
        flush=True,
    )
    if cfg.stack == "gpytorch":
        import gpytorch
        from gpytorch_train_eval import train_eval_gp_gpytorch_default

        device = defaults.TRAINER_GP_DEVICE
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        mean = gpytorch.means.ConstantMean()
        covar = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=int(fold.X_train.shape[-1]))
        )
        dtype = defaults.DTYPE_GP or defaults.get_dtype_gp()
        model = ExactGPModel(fold.X_train, fold.y_train, likelihood, mean, covar).to(dtype=dtype)
        metrics, _y_pred, _std = train_eval_gp_gpytorch_default(
            model,
            fold.X_test,
            fold.y_test,
            num_epochs=defaults.TRAINER_NUM_EPOCHS,
            seed=cell.run_seed,
            num_inits=1,
            lr=defaults.TRAINER_LR,
            convergence_patience=defaults.TRAINER_CONVERGENCE_PATIENCE,
            min_loss_change=defaults.TRAINER_MIN_LOSS_CHANGE,
            optimizer_class=defaults.TRAINER_OPTIMIZER_CLASS or defaults.get_optimizer_class(),
            device=device,
            y_train_mean=fold.y_train_mean,
            y_train_std=fold.y_train_std,
            n_jobs=1,
        )
        restarts = metrics.get("init_restarts") or []
        for restart in restarts:
            if int(restart.get("init_index") or 0) == INIT_INDEX:
                points = _points(restart.get("loss_curve"))
                if points:
                    return points
        if len(restarts) == 1:
            points = _points(restarts[0].get("loss_curve"))
            if points:
                return points
        raise RuntimeError(
            f"{config_id} loss curve empty (restarts={len(restarts)}, "
            f"keys={list(restarts[0].keys()) if restarts else []})"
        )

    from gpplus.training.callbacks import FinalParameterStorageCallback
    from gpplus.training.stop_conditions import (
        ConvergencePatienceStopCondition,
        MinLossChangeStopCondition,
    )
    from gpplus.training.trainer import GPTrainer

    model = build_model(cfg, fold.X_train, fold.y_train)
    init_cls = initializer_for_policy(cfg.init_policy)
    init_kwargs = {}
    if match_g0:
        if config_id != "L":
            raise RuntimeError("matched start is only for L")
        feature_dim = int(fold.X_train.shape[-1])
        g0_length, g0_scale = _g0_positive_hypers(feature_dim)
        init_cls = MatchedG0LogInit
        init_kwargs = {
            "g0_lengthscale": g0_length.detach().cpu(),
            "g0_outputscale": g0_scale.detach().cpu(),
        }
    trainer = GPTrainer(
        model=model,
        num_epochs=defaults.TRAINER_NUM_EPOCHS,
        seed=cell.run_seed,
        num_inits=1,
        stop_conditions=[
            ConvergencePatienceStopCondition(patience=defaults.TRAINER_CONVERGENCE_PATIENCE),
            MinLossChangeStopCondition(min_loss_change=defaults.TRAINER_MIN_LOSS_CHANGE),
        ],
        min_epochs=defaults.TRAINER_MIN_EPOCHS,
        callbacks=[FinalParameterStorageCallback(save_file=None, verbose=False)],
        optimizer_class=defaults.TRAINER_OPTIMIZER_CLASS or defaults.get_optimizer_class(),
        optimizer_kwargs=defaults.TRAINER_OPTIMIZER_KWARGS,
        initializer_class=init_cls,
        initializer_kwargs=init_kwargs,
        device=defaults.TRAINER_GP_DEVICE,
        cholesky_jitter=defaults.TRAINER_CHOLESKY_JITTER,
        n_jobs=1,
        log_lbfgs_inner=True,
    )
    trainer.loss_type = "nll"
    train_results = trainer.train() or []
    if not train_results:
        raise RuntimeError(f"{config_id} training returned no results")
    result = train_results[0]
    points = _points(result.get("lbfgs_inner_metrics"))
    if points:
        return points
    callback_data = result.get("callback_data") or {}
    inner_cb = callback_data.get("LBFGSInnerMetricsCallbackV3") or {}
    if isinstance(inner_cb, dict):
        points = _points(inner_cb.get("lbfgs_parameters"))
        if points:
            return points
    raise RuntimeError(
        f"{config_id} loss curve empty (result keys={sorted(result.keys())}; "
        f"error={result.get('error')})"
    )


def _plot(
    curves: dict[str, list[tuple[int, float]]],
    arms: tuple[str, ...],
    out_path: Path,
    title: str,
    linestyles: dict[str, str] | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    styles = linestyles or {}
    for arm in arms:
        steps = [step for step, _loss in curves[arm]]
        losses = [loss for _step, loss in curves[arm]]
        # Five-curve figures pass linestyles. Draw LS above the other arms.
        zorder = 5 if arm == "LS" and styles else 2
        ax.plot(
            steps,
            losses,
            color=COLORS[arm],
            linestyle=styles.get(arm, "-"),
            linewidth=2.0,
            label=arm,
            zorder=zorder,
        )
    ax.set_xlabel("L-BFGS iteration")
    ax.set_ylabel("Training loss")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _saved_curves(
    paths: dict[str, Path],
    arms: tuple[str, ...],
) -> dict[str, list[tuple[int, float]]]:
    curves = {}
    for arm in arms:
        path = paths.get(arm)
        if path is None:
            curves[arm] = []
            continue
        curves[arm] = curve_from_payload(_load(path))
    return curves


def _run_pair(
    pair_name: str,
    *,
    multid_only: bool = False,
    onedim_only: bool = False,
    saved_only: bool = False,
    problem_filter: str | None = None,
) -> int:
    spec = PAIRS[pair_name]
    arms: tuple[str, ...] = spec["arms"]
    slug = spec["slug"]
    failures = []
    written = []
    saved_count = 0
    retrained_count = 0
    skipped = []

    grids = []
    if not multid_only and spec.get("onedim"):
        grids.append(("onedim", ONEDIM_DIR, spec["onedim"]))
    if not onedim_only and spec.get("multid"):
        grids.append(("multid", MULTID_DIR, spec["multid"]))
    if not grids:
        print(f"pair {pair_name}: no output grids selected", flush=True)
        return 1
    for grid, folder, out_dir in grids:
        grouped = _index_seed0(folder, arms)
        keys = sorted(grouped, key=lambda item: (item[0], item[1], item[2], item[3]))
        for problem, dim, n_train, noise in keys:
            if problem_filter and problem != problem_filter:
                continue
            if grid == "multid" and int(dim) <= 1:
                continue
            paths = grouped[(problem, dim, n_train, noise)]
            stem = _stem(problem, dim, n_train, noise, slug)
            png = out_dir / f"{stem}.png"
            cache = _cache_path(out_dir, stem)
            curves = _saved_curves(paths, arms)
            for arm in arms:
                if curves[arm]:
                    continue
                borrowed = _curve_from_pair_cache(problem, dim, n_train, noise, arm, grid)
                if borrowed:
                    curves[arm] = borrowed
            origin = {arm: ("saved" if curves[arm] else "missing") for arm in arms}
            missing = [arm for arm in arms if not curves[arm]]
            source = None
            if not missing:
                saved_count += 1
                source = "saved loss_curve"
            else:
                cached = _read_cache(cache, arms)
                if cached is not None:
                    curves = cached
                    missing = []
                    source = "cached retrain"
                    retrained_count += 1
                elif (
                    not saved_only
                    and pair_name != "g0-l-ls-s-p"
                    and retrain_allowed(problem, dim, n_train, noise)
                    and all(arm in paths for arm in arms)
                ):
                    if _rosenbrock_training_running():
                        for arm in missing:
                            skipped.append(f"{stem} {arm}")
                            print(
                                f"skip arm {arm} on {stem}: "
                                "retrain would contend with PID 18240",
                                flush=True,
                            )
                    else:
                        try:
                            trained = []
                            for arm in arms:
                                if curves[arm]:
                                    continue
                                curves[arm] = _fit_one(problem, dim, n_train, noise, arm)
                                origin[arm] = "retrained"
                                trained.append(arm)
                            if not all(curves[arm] for arm in arms):
                                raise RuntimeError("retrain returned an empty loss curve")
                            _write_cache(cache, curves, arms, "retrain")
                            parts = []
                            saved_arms = [arm for arm in arms if origin[arm] == "saved"]
                            if saved_arms:
                                parts.append("saved " + "+".join(saved_arms))
                            if trained:
                                parts.append("retrained " + "+".join(trained))
                            source = "; ".join(parts)
                            missing = []
                            retrained_count += 1
                        except Exception as exc:  # noqa: BLE001
                            failures.append(f"{stem}: {exc}")
                            print(f"FAILED {stem}: {exc}", flush=True)
                            continue
                else:
                    for arm in missing:
                        skipped.append(f"{stem} {arm}")
                        print(
                            f"skip arm {arm} on {stem}: "
                            "no saved loss_curve and retrain is not allowed",
                            flush=True,
                        )
            present = [arm for arm in arms if curves.get(arm)]
            if not present:
                continue
            if source is None:
                source = "saved " + "+".join(present)
                if missing:
                    source += "; skipped " + "+".join(missing)
            title = (
                f"{problem}  D={dim}  N={n_train}  $\\sigma$={noise:g}\n"
                f"init {INIT_INDEX}, seed {SEED_INDEX}"
            )
            if pair_name == "g0-l-ls-s-p":
                styles = FIVE_LINESTYLES
                _assert_iter_loss_out(png, "iter_loss_g0_l_ls_s_p")
            elif pair_name == "g0-l-ls-p":
                styles = FOUR_ARM_LINESTYLES
                _assert_iter_loss_out(png, "iter_loss_g0_l_ls_p")
            else:
                styles = None
            _plot(curves, tuple(present), png, title, linestyles=styles)
            written.append(png)
            print(f"wrote {png}  ({source})", flush=True)

    print("", flush=True)
    print(f"pair {pair_name}: {' vs '.join(arms)}", flush=True)
    print(
        f"init {INIT_INDEX} (first of the saved restarts), seed index {SEED_INDEX}.",
        flush=True,
    )
    print(f"from saved curves: {saved_count}", flush=True)
    print(f"from retrain: {retrained_count}", flush=True)
    print(f"skipped: {len(skipped)}", flush=True)
    print(f"onedim folder: {spec['onedim']}", flush=True)
    if spec.get("multid"):
        print(f"multid folder: {spec['multid']}", flush=True)
    for path in written:
        print(path, flush=True)
    if failures:
        print("failures:", flush=True)
        for line in failures:
            print(line, flush=True)
        return 1
    return 0


MEAN_ONEDIM = BRIT / "plots_onedim_ablation" / "figures" / "iter_loss_g0_l_mean"
MEAN_MULTID = BRIT / "plots_multid_ablation" / "figures" / "iter_loss_g0_l_mean"
MEAN_ARMS = ("G0", "L")
N_SEEDS = 10


def _darker(color: str, factor: float = 0.6) -> tuple[float, float, float, float]:
    import matplotlib.colors as mcolors

    red, green, blue, _alpha = mcolors.to_rgba(color)
    return (red * factor, green * factor, blue * factor, 1.0)


def _json_for_seed(
    folder: Path,
    problem: str,
    dim: int,
    n_train: int,
    noise: float,
    seed: int,
    arm: str,
) -> Path:
    train_size = int(n_train // dim) if dim else int(n_train)
    return folder / (
        f"{problem}_D{dim}_ts{train_size}_n{noise}_seed{seed}_cfg{arm}.json"
    )


def _arm_seed_cache_path(
    grid: str,
    problem: str,
    dim: int,
    n_train: int,
    noise: float,
    seed: int,
    arm: str,
) -> Path:
    """Per-seed curve. Lives under the mean figure folder, not in fullbench JSON."""
    root = MEAN_ONEDIM if grid == "onedim" else MEAN_MULTID
    name = (
        f"{problem}_D{dim}_N{n_train}_{_noise_tag(noise)}"
        f"_init{INIT_INDEX}_seed{seed}_{arm}.json"
    )
    return root / "curves" / name


def _l_seed_cache_path(
    grid: str,
    problem: str,
    dim: int,
    n_train: int,
    noise: float,
    seed: int,
) -> Path:
    return _arm_seed_cache_path(grid, problem, dim, n_train, noise, seed, "L")


L2_ONEDIM = BRIT / "plots_onedim_ablation" / "figures" / "iter_loss_g0_l2"
L2_MEAN_ONEDIM = BRIT / "plots_onedim_ablation" / "figures" / "iter_loss_g0_l_mean2"
L2_MULTID = BRIT / "plots_multid_ablation" / "figures" / "iter_loss_g0_l2"
L2_MEAN_MULTID = BRIT / "plots_multid_ablation" / "figures" / "iter_loss_g0_l_mean2"
_L2_NAMES = {"iter_loss_g0_l2", "iter_loss_g0_l_mean2"}
_OLD_PLOT_NAMES = {
    "iter_loss_g0_l",
    "iter_loss_g0_l_mean",
    "iter_loss_g0_p",
    "iter_loss_g0_l_p",
    "iter_loss_g0_l_ls_s_p",
}


def _assert_l2_path(path: Path) -> None:
    parts = set(path.parts)
    if parts & _OLD_PLOT_NAMES:
        raise RuntimeError(f"refusing to write an existing plot folder: {path}")
    if not (parts & _L2_NAMES):
        raise RuntimeError(f"refusing to write outside the new L folders: {path}")
    if "fullbench" in str(path):
        raise RuntimeError(f"refusing to write a fullbench result: {path}")


def _assert_mean_side_path(path: Path) -> None:
    parts = set(path.parts)
    if "iter_loss_g0_l_mean" not in parts:
        raise RuntimeError(f"refusing to write outside the mean folder: {path}")
    blocked = {
        "iter_loss_g0_l",
        "iter_loss_g0_p",
        "iter_loss_g0_l_p",
        "iter_loss_g0_l_ls_s_p",
    }
    if parts & blocked:
        raise RuntimeError(f"refusing to write into an existing plot folder: {path}")
    if "fullbench" in str(path):
        raise RuntimeError(f"refusing to write a fullbench result: {path}")


def _read_arm_seed_cache(
    grid: str,
    problem: str,
    dim: int,
    n_train: int,
    noise: float,
    seed: int,
    arm: str,
) -> list[tuple[int, float]]:
    path = _arm_seed_cache_path(grid, problem, dim, n_train, noise, seed, arm)
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("seed_index", -1)) != int(seed):
        return []
    if payload.get("arm") != arm:
        return []
    return _points(payload.get("curve"))


def _read_l_seed_cache(
    grid: str,
    problem: str,
    dim: int,
    n_train: int,
    noise: float,
    seed: int,
) -> list[tuple[int, float]]:
    return _read_arm_seed_cache(grid, problem, dim, n_train, noise, seed, "L")


def _write_arm_seed_cache(
    grid: str,
    problem: str,
    dim: int,
    n_train: int,
    noise: float,
    seed: int,
    arm: str,
    points: list[tuple[int, float]],
) -> Path:
    path = _arm_seed_cache_path(grid, problem, dim, n_train, noise, seed, arm)
    _assert_mean_side_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "init_index": INIT_INDEX,
        "seed_index": int(seed),
        "arm": arm,
        "source": "retrain",
        "curve": [{"iter": step, "loss": loss} for step, loss in points],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _write_l_seed_cache(
    grid: str,
    problem: str,
    dim: int,
    n_train: int,
    noise: float,
    seed: int,
    points: list[tuple[int, float]],
) -> Path:
    return _write_arm_seed_cache(grid, problem, dim, n_train, noise, seed, "L", points)


def _saved_init_curve(
    folder: Path,
    problem: str,
    dim: int,
    n_train: int,
    noise: float,
    seed: int,
    arm: str,
    grid: str,
) -> list[tuple[int, float]]:
    """Init 1 loss curve for one seed. Reads JSON, then a side cache. Does not write JSON."""
    path = _json_for_seed(folder, problem, dim, n_train, noise, seed, arm)
    if path.is_file():
        points = curve_from_payload(_load(path))
        if points:
            return points
    if arm in MEAN_ARMS:
        cached = _read_arm_seed_cache(grid, problem, dim, n_train, noise, seed, arm)
        if cached:
            return cached
    if seed != SEED_INDEX:
        return []
    return _curve_from_pair_cache(problem, dim, n_train, noise, arm, grid)


def _mean_curve(runs: list[list[tuple[int, float]]]) -> tuple[list[int], list[float]]:
    """Mean loss at each iteration. A run that has ended keeps its last loss."""
    if not runs:
        return [], []
    max_iter = max(run[-1][0] for run in runs if run)
    xs: list[int] = []
    ys: list[float] = []
    for step in range(1, max_iter + 1):
        vals = []
        for run in runs:
            chosen = None
            for iter_i, loss in run:
                if iter_i <= step:
                    chosen = loss
                else:
                    break
            if chosen is not None:
                vals.append(chosen)
        if vals:
            xs.append(step)
            ys.append(sum(vals) / len(vals))
    return xs, ys


def _plot_mean_pair(
    by_arm: dict[str, list[tuple[int, list[tuple[int, float]]]]],
    out_path: Path,
    title: str,
    folder_name: str = "iter_loss_g0_l_mean",
) -> None:
    """Thin line per seed, thick mean, tick and label at the mean iteration count."""
    if out_path.parent.name != folder_name:
        raise RuntimeError(f"refusing to write outside {folder_name}: {out_path}")
    if folder_name == "iter_loss_g0_l_mean2":
        _assert_l2_path(out_path)
    else:
        _assert_mean_side_path(out_path)
    fig, ax = plt.subplots(figsize=(8, 5))
    drawn: list[tuple[str, list[list[tuple[int, float]]]]] = []
    for arm in MEAN_ARMS:
        runs = [points for _seed, points in by_arm.get(arm, []) if points]
        if not runs:
            continue
        color = COLORS[arm]
        for run in runs:
            ax.plot(
                [step for step, _loss in run],
                [loss for _step, loss in run],
                color=color,
                alpha=0.75,
                linestyle="-",
                linewidth=0.6,
                zorder=1,
            )
        drawn.append((arm, runs))
    all_losses: list[float] = []
    for _arm, runs in drawn:
        for run in runs:
            all_losses.extend(loss for _step, loss in run)
    y_span = (max(all_losses) - min(all_losses)) if all_losses else 1.0
    tick_h = y_span * 0.11
    for arm, runs in drawn:
        xs, ys = _mean_curve(runs)
        if not xs:
            continue
        avg_color = _darker(COLORS[arm])
        ax.plot(xs, ys, color=avg_color, linestyle="-", linewidth=2.5, label=arm, alpha=0.85, zorder=2)
        mean_n = sum(run[-1][0] for run in runs) / len(runs)
        idx = min(range(len(xs)), key=lambda i: abs(xs[i] - mean_n))
        x_tick = xs[idx]
        y_tick = ys[idx]
        ax.plot(
            [x_tick, x_tick],
            [y_tick - tick_h / 2, y_tick + tick_h / 2],
            color=avg_color,
            linewidth=2,
            linestyle=":",
            zorder=3,
        )
        ax.annotate(
            f"{mean_n:.1f}",
            xy=(x_tick, y_tick),
            xytext=(6, 8),
            textcoords="offset points",
            color=avg_color,
            fontsize=8,
            zorder=4,
        )
    ax.set_xlabel("L-BFGS iteration")
    ax.set_ylabel("Training loss")
    ax.set_title(title, fontsize=9)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)
    fig.subplots_adjust(left=0.1, right=0.96, top=0.90, bottom=0.12)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


L3_MEAN_ONEDIM = BRIT / "plots_onedim_ablation" / "figures" / "iter_loss_g0_l_mean3"
L3_MEAN_MULTID = BRIT / "plots_multid_ablation" / "figures" / "iter_loss_g0_l_mean3"
_MEAN3_NAME = "iter_loss_g0_l_mean3"
_BLOCKED_PLOT_FOLDERS = _OLD_PLOT_NAMES | {
    "iter_loss_g0_l2",
    "iter_loss_g0_l_mean2",
    "iter_loss_g0_l_mean2_large",
}


def _assert_mean3_path(path: Path) -> None:
    parts = set(path.parts)
    if _MEAN3_NAME not in parts:
        raise RuntimeError(f"refusing to write outside iter_loss_g0_l_mean3: {path}")
    if parts & _BLOCKED_PLOT_FOLDERS:
        raise RuntimeError(f"refusing to write an existing plot folder: {path}")
    if "fullbench" in str(path):
        raise RuntimeError(f"refusing to write a fullbench result: {path}")


L4_MEAN_ONEDIM = BRIT / "plots_onedim_ablation" / "figures" / "iter_loss_g0_l_mean4"
L4_MEAN_MULTID = BRIT / "plots_multid_ablation" / "figures" / "iter_loss_g0_l_mean4"
_MEAN4_NAME = "iter_loss_g0_l_mean4"


def _assert_mean4_path(path: Path) -> None:
    parts = set(path.parts)
    if _MEAN4_NAME not in parts:
        raise RuntimeError(f"refusing to write outside iter_loss_g0_l_mean4: {path}")
    blocked = _BLOCKED_PLOT_FOLDERS | {_MEAN3_NAME}
    if parts & blocked:
        raise RuntimeError(f"refusing to write an existing plot folder: {path}")
    if "fullbench" in str(path):
        raise RuntimeError(f"refusing to write a fullbench result: {path}")


def _plot_mean_pair_large(
    by_arm: dict[str, list[tuple[int, list[tuple[int, float]]]]],
    out_path: Path,
    title: str,
    folder_name: str = _MEAN3_NAME,
) -> None:
    """Same mean figure, sized so type stays readable at about 0.32 of a page."""
    if out_path.parent.name != folder_name:
        raise RuntimeError(f"refusing to write outside {folder_name}: {out_path}")
    if folder_name == _MEAN3_NAME:
        _assert_mean3_path(out_path)
    elif folder_name == _MEAN4_NAME:
        _assert_mean4_path(out_path)
    else:
        raise RuntimeError(f"refusing to write outside the large mean folders: {out_path}")
    # Mean3 is sized for about 0.32 of a two-column page (~2.3 in).
    # Mean4 is placed wider, about 0.48 of the page (~3.4 in). A smaller
    # canvas keeps these same font sizes larger at that width.
    if folder_name == _MEAN4_NAME:
        fig, ax = plt.subplots(figsize=(4.6, 6.2))
    else:
        fig, ax = plt.subplots(figsize=(6.4, 9.2))
    drawn: list[tuple[str, list[list[tuple[int, float]]]]] = []
    for arm in MEAN_ARMS:
        runs = [points for _seed, points in by_arm.get(arm, []) if points]
        if not runs:
            continue
        color = COLORS[arm]
        for run in runs:
            ax.plot(
                [step for step, _loss in run],
                [loss for _step, loss in run],
                color=color,
                alpha=0.75,
                linestyle="-",
                linewidth=1.8,
                zorder=1,
            )
        drawn.append((arm, runs))
    all_losses: list[float] = []
    for _arm, runs in drawn:
        for run in runs:
            all_losses.extend(loss for _step, loss in run)
    y_span = (max(all_losses) - min(all_losses)) if all_losses else 1.0
    tick_h = y_span * 0.11
    for arm, runs in drawn:
        xs, ys = _mean_curve(runs)
        if not xs:
            continue
        avg_color = _darker(COLORS[arm])
        ax.plot(
            xs,
            ys,
            color=avg_color,
            linestyle="-",
            linewidth=6.0,
            label=arm,
            alpha=0.85,
            zorder=2,
        )
        mean_n = sum(run[-1][0] for run in runs) / len(runs)
        idx = min(range(len(xs)), key=lambda i: abs(xs[i] - mean_n))
        x_tick = xs[idx]
        y_tick = ys[idx]
        ax.plot(
            [x_tick, x_tick],
            [y_tick - tick_h / 2, y_tick + tick_h / 2],
            color=avg_color,
            linewidth=4.5,
            linestyle=":",
            zorder=3,
        )
        ax.annotate(
            f"{mean_n:.1f}",
            xy=(x_tick, y_tick),
            xytext=(8, 12),
            textcoords="offset points",
            color=avg_color,
            fontsize=22,
            zorder=4,
        )
    ax.set_xlabel("L-BFGS iteration", fontsize=28, labelpad=12)
    ax.set_ylabel("Training loss", fontsize=28, labelpad=12)
    if title:
        ax.set_title(title, fontsize=26, pad=14)
    ax.tick_params(axis="both", which="major", labelsize=24, width=1.6, length=8)
    ax.legend(loc="best", fontsize=24, framealpha=0.92)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)
    if folder_name == _MEAN4_NAME:
        fig.subplots_adjust(left=0.36, right=0.97, top=0.96, bottom=0.16)
    else:
        fig.subplots_adjust(left=0.20, right=0.97, top=0.74 if title else 0.97, bottom=0.12)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _redraw_mean3() -> int:
    """Four matched mean figures from saved curves. Does not train."""
    cells = (
        ("onedim", "damped_sine", 1, 20, 0.08),
        ("multid", "wing", 10, 200, 0.08),
        ("multid", "ackley", 20, 400, 0.08),
        ("multid", "ackley", 40, 800, 0.08),
    )
    for grid, problem, dim, n_train, noise in cells:
        if grid == "multid" and abs(float(noise)) < 1e-15:
            raise RuntimeError("refusing sigma 0 on multi-D")
        folder = ONEDIM_DIR if grid == "onedim" else MULTID_DIR
        out_dir = L3_MEAN_ONEDIM if grid == "onedim" else L3_MEAN_MULTID
        by_arm: dict[str, list[tuple[int, list[tuple[int, float]]]]] = {
            "G0": [],
            "L": [],
        }
        for seed in range(N_SEEDS):
            g0_points = _saved_init_curve(
                folder, problem, dim, n_train, noise, seed, "G0", grid
            )
            l_points = _read_l2_curve(grid, problem, dim, n_train, noise, seed)
            if g0_points:
                by_arm["G0"].append((seed, g0_points))
            if l_points:
                by_arm["L"].append((seed, l_points))
        counts = ", ".join(f"{arm} {len(by_arm[arm])} seeds" for arm in ("G0", "L"))
        print(
            f"{problem} D={dim} N={n_train} sigma={noise:g} {counts}",
            flush=True,
        )
        if len(by_arm["G0"]) != N_SEEDS or len(by_arm["L"]) != N_SEEDS:
            raise RuntimeError(f"refusing to plot {problem} without 10 saved seeds")
        png = out_dir / (
            f"{problem}_D{dim}_N{n_train}_{_noise_tag(noise)}"
            f"_init{INIT_INDEX}_g0_l_mean.png"
        )
        _plot_mean_pair_large(
            by_arm,
            png,
            f"{problem}\n"
            f"D={dim}   N={n_train}   $\\sigma$={noise:g}\n"
            f"init {INIT_INDEX}\n"
            f"G0 {len(by_arm['G0'])} seeds, L {len(by_arm['L'])} seeds",
        )
        print(f"wrote {png}", flush=True)
    return 0


def _redraw_mean4() -> int:
    """1D, wing, and Ackley mean figures. Same drawing as mean5, written to mean4."""
    for grid, problem, dim, n_train, noise in _mean_scope():
        if grid == "multid" and abs(float(noise)) < 1e-15:
            raise RuntimeError("refusing sigma 0 on multi-D")
        folder = ONEDIM_DIR if grid == "onedim" else MULTID_DIR
        out_dir = L4_MEAN_ONEDIM if grid == "onedim" else L4_MEAN_MULTID
        by_arm: dict[str, list[tuple[int, list[tuple[int, float]]]]] = {
            "G0": [],
            "L": [],
        }
        for seed in range(N_SEEDS):
            g0_points = _saved_init_curve(
                folder, problem, dim, n_train, noise, seed, "G0", grid
            )
            l_points = _read_l2_curve(grid, problem, dim, n_train, noise, seed)
            if g0_points:
                by_arm["G0"].append((seed, g0_points))
            if l_points:
                by_arm["L"].append((seed, l_points))
        counts = ", ".join(f"{arm} {len(by_arm[arm])} seeds" for arm in ("G0", "L"))
        print(
            f"{problem} D={dim} N={n_train} sigma={noise:g} {counts}",
            flush=True,
        )
        if len(by_arm["G0"]) != N_SEEDS or len(by_arm["L"]) != N_SEEDS:
            raise RuntimeError(f"refusing to plot {problem} without 10 saved seeds")
        png = out_dir / (
            f"{problem}_D{dim}_N{n_train}_{_noise_tag(noise)}"
            f"_init{INIT_INDEX}_g0_l_mean4.png"
        )
        _plot_mean5(by_arm, png)
        print(f"wrote {png}", flush=True)
    return 0


L5_MEAN_ONEDIM = BRIT / "plots_onedim_ablation" / "figures" / "iter_loss_g0_l_mean5"
L5_MEAN_MULTID = BRIT / "plots_multid_ablation" / "figures" / "iter_loss_g0_l_mean5"
_MEAN5_NAME = "iter_loss_g0_l_mean5"
# Mean2 canvas is figsize (8, 5). Mean5 is 70% of both sides, so the ratio stays 8:5.
_MEAN5_CANVAS = (8.0 * 0.7, 5.0 * 0.7)


def _assert_mean5_path(path: Path) -> None:
    parts = set(path.parts)
    if _MEAN5_NAME not in parts:
        raise RuntimeError(f"refusing to write outside iter_loss_g0_l_mean5: {path}")
    blocked = _BLOCKED_PLOT_FOLDERS | {_MEAN3_NAME, _MEAN4_NAME, "iter_loss_g0_l_mean2"}
    if parts & blocked:
        raise RuntimeError(f"refusing to write an existing plot folder: {path}")
    if "fullbench" in str(path):
        raise RuntimeError(f"refusing to write a fullbench result: {path}")


def _plot_mean5(
    by_arm: dict[str, list[tuple[int, list[tuple[int, float]]]]],
    out_path: Path,
) -> None:
    """Mean2 drawing at 70% canvas, larger type, no title."""
    if out_path.parent.name != _MEAN4_NAME:
        raise RuntimeError(f"refusing to write outside {_MEAN4_NAME}: {out_path}")
    _assert_mean4_path(out_path)
    fig, ax = plt.subplots(figsize=_MEAN5_CANVAS)
    drawn: list[tuple[str, list[list[tuple[int, float]]]]] = []
    for arm in MEAN_ARMS:
        runs = [points for _seed, points in by_arm.get(arm, []) if points]
        if not runs:
            continue
        color = COLORS[arm]
        for run in runs:
            ax.plot(
                [step for step, _loss in run],
                [loss for _step, loss in run],
                color=color,
                alpha=0.75,
                linestyle="-",
                linewidth=0.6,
                zorder=1,
            )
        drawn.append((arm, runs))
    all_losses: list[float] = []
    for _arm, runs in drawn:
        for run in runs:
            all_losses.extend(loss for _step, loss in run)
    y_span = (max(all_losses) - min(all_losses)) if all_losses else 1.0
    tick_h = y_span * 0.11
    for arm, runs in drawn:
        xs, ys = _mean_curve(runs)
        if not xs:
            continue
        avg_color = _darker(COLORS[arm])
        ax.plot(
            xs,
            ys,
            color=avg_color,
            linestyle="-",
            linewidth=2.5,
            label=arm,
            alpha=0.85,
            zorder=2,
        )
        mean_n = sum(run[-1][0] for run in runs) / len(runs)
        idx = min(range(len(xs)), key=lambda i: abs(xs[i] - mean_n))
        x_tick = xs[idx]
        y_tick = ys[idx]
        ax.plot(
            [x_tick, x_tick],
            [y_tick - tick_h / 2, y_tick + tick_h / 2],
            color=avg_color,
            linewidth=2,
            linestyle=":",
            zorder=3,
        )
        ax.annotate(
            f"{mean_n:.1f}",
            xy=(x_tick, y_tick),
            xytext=(8, 10),
            textcoords="offset points",
            color=avg_color,
            fontsize=13,
            zorder=4,
        )
    ax.set_xlabel("L-BFGS iteration", fontsize=16)
    ax.set_ylabel("Training loss", fontsize=16)
    ax.tick_params(axis="both", which="major", labelsize=14)
    ax.legend(loc="best", fontsize=14, framealpha=0.92)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)
    fig.subplots_adjust(left=0.18, right=0.97, top=0.96, bottom=0.18)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _redraw_mean5() -> int:
    """Four mean figures from saved curves. 70% of the mean2 canvas. No title."""
    cells = (
        ("onedim", "damped_sine", 1, 20, 0.08),
        ("multid", "wing", 10, 200, 0.08),
        ("multid", "ackley", 20, 400, 0.08),
        ("multid", "ackley", 40, 800, 0.08),
    )
    for grid, problem, dim, n_train, noise in cells:
        if grid == "multid" and abs(float(noise)) < 1e-15:
            raise RuntimeError("refusing sigma 0 on multi-D")
        folder = ONEDIM_DIR if grid == "onedim" else MULTID_DIR
        out_dir = L5_MEAN_ONEDIM if grid == "onedim" else L5_MEAN_MULTID
        by_arm: dict[str, list[tuple[int, list[tuple[int, float]]]]] = {
            "G0": [],
            "L": [],
        }
        for seed in range(N_SEEDS):
            g0_points = _saved_init_curve(
                folder, problem, dim, n_train, noise, seed, "G0", grid
            )
            l_points = _read_l2_curve(grid, problem, dim, n_train, noise, seed)
            if g0_points:
                by_arm["G0"].append((seed, g0_points))
            if l_points:
                by_arm["L"].append((seed, l_points))
        counts = ", ".join(f"{arm} {len(by_arm[arm])} seeds" for arm in ("G0", "L"))
        print(
            f"{problem} D={dim} N={n_train} sigma={noise:g} {counts}",
            flush=True,
        )
        if len(by_arm["G0"]) != N_SEEDS or len(by_arm["L"]) != N_SEEDS:
            raise RuntimeError(f"refusing to plot {problem} without 10 saved seeds")
        png = out_dir / (
            f"{problem}_D{dim}_N{n_train}_{_noise_tag(noise)}"
            f"_init{INIT_INDEX}_g0_l_mean5.png"
        )
        _plot_mean5(by_arm, png)
        print(f"wrote {png}", flush=True)
    return 0


def _mean_scope() -> list[tuple[str, str, int, int, float]]:
    """(grid, problem, dim, n_train, noise) for the 1D toys plus wing and ackley."""
    rows: list[tuple[str, str, int, int, float]] = []
    for problem in ONEDIM_PROBLEMS:
        for noise in ONEDIM_NOISES:
            rows.append(("onedim", problem, 1, 20, float(noise)))
    for n_train in (50, 200):
        for noise in SECTION_43_NOISES:
            rows.append(("multid", "wing", 10, n_train, float(noise)))
    for dim, sizes in ((20, (100, 400)), (40, (200, 800))):
        for n_train in sizes:
            for noise in SECTION_43_NOISES:
                rows.append(("multid", "ackley", dim, n_train, float(noise)))
    return rows


def _run_g0_l_mean() -> int:
    """G0 vs L, thin line per seed (init 1) and a thick mean. No retraining."""
    written = []
    for grid, problem, dim, n_train, noise in _mean_scope():
        folder = ONEDIM_DIR if grid == "onedim" else MULTID_DIR
        out_dir = MEAN_ONEDIM if grid == "onedim" else MEAN_MULTID
        by_arm: dict[str, list[tuple[int, list[tuple[int, float]]]]] = {}
        for arm in MEAN_ARMS:
            present = []
            missing = []
            for seed in range(N_SEEDS):
                points = _saved_init_curve(folder, problem, dim, n_train, noise, seed, arm, grid)
                if points:
                    present.append((seed, points))
                else:
                    missing.append(seed)
            by_arm[arm] = present
            print(
                f"{problem} D={dim} N={n_train} sigma={noise:g} {arm}: "
                f"{len(present)} seeds { [s for s, _p in present] }; missing {missing}",
                flush=True,
            )
            if missing:
                print(f"  no saved curve for {arm} seeds {missing}", flush=True)
        if not any(by_arm[arm] for arm in MEAN_ARMS):
            continue
        counts = ", ".join(f"{arm} {len(by_arm[arm])} seeds" for arm in MEAN_ARMS)
        title = (
            f"{problem}  D={dim}  N={n_train}  $\\sigma$={noise:g}\n"
            f"init {INIT_INDEX}; {counts}"
        )
        png = out_dir / (
            f"{problem}_D{dim}_N{n_train}_{_noise_tag(noise)}"
            f"_init{INIT_INDEX}_g0_l_mean.png"
        )
        _plot_mean_pair(by_arm, png, title)
        written.append(png)
        print(f"wrote {png}", flush=True)
    print("", flush=True)
    print(f"onedim folder: {MEAN_ONEDIM}", flush=True)
    print(f"multid folder: {MEAN_MULTID}", flush=True)
    print(f"figures: {len(written)}", flush=True)
    return 0


def _retrain_missing_g0_multid() -> int:
    """Train G0, init 1, seeds 1-9, wing and ackley only. Does not train L."""
    trained = 0
    already = 0
    cells = [
        row for row in _mean_scope()
        if row[0] == "multid" and row[1] in ("wing", "ackley")
    ]
    if len(cells) != 12:
        raise RuntimeError(f"expected 12 wing/ackley cells, found {len(cells)}")
    for grid, problem, dim, n_train, noise in cells:
        if abs(float(noise)) < 1e-15:
            raise RuntimeError("refusing sigma 0 on multi-D")
        for seed in range(1, N_SEEDS):
            if _saved_init_curve(
                MULTID_DIR, problem, dim, n_train, noise, seed, "G0", grid
            ):
                already += 1
                continue
            points = _fit_one(problem, dim, n_train, noise, "G0", seed_index=seed)
            path = _write_arm_seed_cache(
                grid, problem, dim, n_train, noise, seed, "G0", points
            )
            trained += 1
            print(f"cached {path}", flush=True)
    print(f"G0 seeds already saved: {already}", flush=True)
    print(f"G0 curves trained: {trained}", flush=True)
    return 0


def _retrain_missing_l() -> int:
    """Train L, init 1, only for seeds that have no saved loss curve."""
    trained = 0
    already = 0
    for grid, problem, dim, n_train, noise in _mean_scope():
        if grid == "multid" and abs(float(noise)) < 1e-15:
            raise RuntimeError("refusing sigma 0 on multi-D")
        folder = ONEDIM_DIR if grid == "onedim" else MULTID_DIR
        for seed in range(N_SEEDS):
            if _saved_init_curve(folder, problem, dim, n_train, noise, seed, "L", grid):
                already += 1
                continue
            points = _fit_one(problem, dim, n_train, noise, "L", seed_index=seed)
            path = _write_l_seed_cache(grid, problem, dim, n_train, noise, seed, points)
            trained += 1
            print(f"cached {path}", flush=True)
    print(f"L seeds already saved: {already}", flush=True)
    print(f"L seeds trained: {trained}", flush=True)
    return 0


def _g0_positive_hypers(dim: int):
    """G0 init-1 lengthscale and outputscale (softplus of the default raw zeros)."""
    import gpytorch
    import torch

    import defaults
    from build_model import ExactGPModel

    defaults._resolve_torch_deps()
    dtype = defaults.DTYPE_GP
    train_x = torch.zeros(4, int(dim), dtype=dtype)
    train_y = torch.zeros(4, dtype=dtype)
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    mean = gpytorch.means.ConstantMean()
    covar = gpytorch.kernels.ScaleKernel(
        gpytorch.kernels.RBFKernel(ard_num_dims=int(dim))
    )
    model = ExactGPModel(train_x, train_y, likelihood, mean, covar).to(dtype=dtype)
    length = model.covar_module.base_kernel.lengthscale.detach().clone()
    scale = model.covar_module.outputscale.detach().clone()
    return length, scale


def _flat(values) -> list[float]:
    import torch

    tensor = torch.as_tensor(values).detach().reshape(-1).double().cpu()
    return [float(item) for item in tensor]


def _check_matched_start() -> int:
    """Print one 1D cell and one wing cell. Stop if 10**log10(L) != G0."""
    import torch

    from build_model import build_model
    from configs import get_config

    import defaults

    defaults._resolve_torch_deps()
    dtype = defaults.DTYPE_GP
    failed = False
    for label, dim in (("1D", 1), ("wing", 10)):
        g0_length, g0_scale = _g0_positive_hypers(dim)
        train_x = torch.zeros(4, dim, dtype=dtype)
        train_y = torch.zeros(4, dtype=dtype)
        model = build_model(get_config("L"), train_x, train_y)
        MatchedG0LogInit(
            num_runs=1,
            g0_lengthscale=g0_length,
            g0_outputscale=g0_scale,
        ).initialize(model, 0)
        got_length = 10 ** model.covar_module.base_kernel.lengthscale.detach()
        got_scale = 10 ** model.covar_module.outputscale.detach()
        length_ok = torch.allclose(got_length.reshape(-1), g0_length.reshape(-1))
        scale_ok = torch.allclose(got_scale.reshape(-1), g0_scale.reshape(-1))
        print(f"{label} G0 lengthscale {_flat(g0_length)}", flush=True)
        print(f"{label} G0 outputscale {_flat(g0_scale)}", flush=True)
        print(f"{label} L after 10**log10 lengthscale {_flat(got_length)}", flush=True)
        print(f"{label} L after 10**log10 outputscale {_flat(got_scale)}", flush=True)
        print(f"{label} match {bool(length_ok and scale_ok)}", flush=True)
        if not (length_ok and scale_ok):
            failed = True
    if failed:
        print("STOP: L start does not match G0", flush=True)
        return 1
    return 0


def _l2_curve_path(
    grid: str,
    problem: str,
    dim: int,
    n_train: int,
    noise: float,
    seed: int,
    arm: str = "L",
) -> Path:
    root = L2_MEAN_ONEDIM if grid == "onedim" else L2_MEAN_MULTID
    path = root / "curves" / (
        f"{problem}_D{dim}_N{n_train}_{_noise_tag(noise)}"
        f"_init{INIT_INDEX}_seed{seed}_{arm}.json"
    )
    _assert_l2_path(path)
    return path


def _read_l2_curve(
    grid: str,
    problem: str,
    dim: int,
    n_train: int,
    noise: float,
    seed: int,
    arm: str = "L",
) -> list[tuple[int, float]]:
    path = _l2_curve_path(grid, problem, dim, n_train, noise, seed, arm)
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = "matched-g0" if arm == "L" else "g0-init1"
    if payload.get("arm") != arm or payload.get("source") != expected:
        return []
    if int(payload.get("seed_index", -1)) != int(seed):
        return []
    return _points(payload.get("curve"))


def _write_l2_curve(
    grid: str,
    problem: str,
    dim: int,
    n_train: int,
    noise: float,
    seed: int,
    points: list[tuple[int, float]],
    arm: str = "L",
) -> Path:
    path = _l2_curve_path(grid, problem, dim, n_train, noise, seed, arm)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "init_index": INIT_INDEX,
        "seed_index": int(seed),
        "arm": arm,
        "source": "matched-g0" if arm == "L" else "g0-init1",
        "curve": [{"iter": step, "loss": loss} for step, loss in points],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _train_matched_l() -> int:
    trained = 0
    already = 0
    for grid, problem, dim, n_train, noise in _mean_scope():
        if grid == "multid" and abs(float(noise)) < 1e-15:
            raise RuntimeError("refusing sigma 0 on multi-D")
        for seed in range(N_SEEDS):
            if _read_l2_curve(grid, problem, dim, n_train, noise, seed):
                already += 1
                continue
            points = _fit_one(
                problem, dim, n_train, noise, "L", seed_index=seed, match_g0=True
            )
            path = _write_l2_curve(grid, problem, dim, n_train, noise, seed, points)
            trained += 1
            print(f"cached {path}", flush=True)
    print(f"matched L already saved: {already}", flush=True)
    print(f"matched L trained: {trained}", flush=True)
    return 0


def _plot_l2_figures() -> int:
    """Seed-0 pair figures and all-seed mean figures, new folders only."""
    for grid, problem, dim, n_train, noise in _mean_scope():
        if grid == "multid" and abs(float(noise)) < 1e-15:
            raise RuntimeError("refusing sigma 0 on multi-D")
        folder = ONEDIM_DIR if grid == "onedim" else MULTID_DIR
        single_dir = L2_ONEDIM if grid == "onedim" else L2_MULTID
        mean_dir = L2_MEAN_ONEDIM if grid == "onedim" else L2_MEAN_MULTID
        by_arm: dict[str, list[tuple[int, list[tuple[int, float]]]]] = {
            "G0": [],
            "L": [],
        }
        for seed in range(N_SEEDS):
            g0_points = _saved_init_curve(
                folder, problem, dim, n_train, noise, seed, "G0", grid
            )
            l_points = _read_l2_curve(grid, problem, dim, n_train, noise, seed)
            if g0_points:
                by_arm["G0"].append((seed, g0_points))
            if l_points:
                by_arm["L"].append((seed, l_points))
        print(
            f"{problem} D={dim} N={n_train} sigma={noise:g} "
            f"G0 {len(by_arm['G0'])} seeds L {len(by_arm['L'])} seeds",
            flush=True,
        )
        seed0 = {arm: dict(by_arm[arm]).get(SEED_INDEX, []) for arm in ("G0", "L")}
        if seed0["G0"] and seed0["L"]:
            png = single_dir / (
                f"{problem}_D{dim}_N{n_train}_{_noise_tag(noise)}"
                f"_init{INIT_INDEX}_seed{SEED_INDEX}_g0_l.png"
            )
            _assert_l2_path(png)
            _plot(
                seed0,
                ("G0", "L"),
                png,
                f"{problem}  D={dim}  N={n_train}  $\\sigma$={noise:g}\n"
                f"init {INIT_INDEX}, seed {SEED_INDEX}",
            )
            print(f"wrote {png}", flush=True)
        counts = ", ".join(f"{arm} {len(by_arm[arm])} seeds" for arm in ("G0", "L"))
        mean_png = mean_dir / (
            f"{problem}_D{dim}_N{n_train}_{_noise_tag(noise)}"
            f"_init{INIT_INDEX}_g0_l_mean.png"
        )
        _plot_mean_pair(
            by_arm,
            mean_png,
            f"{problem}  D={dim}  N={n_train}  $\\sigma$={noise:g}\n"
            f"init {INIT_INDEX}; {counts}",
            folder_name="iter_loss_g0_l_mean2",
        )
        print(f"wrote {mean_png}", flush=True)
    print(f"onedim pair folder: {L2_ONEDIM}", flush=True)
    print(f"onedim mean folder: {L2_MEAN_ONEDIM}", flush=True)
    print(f"multid pair folder: {L2_MULTID}", flush=True)
    print(f"multid mean folder: {L2_MEAN_MULTID}", flush=True)
    return 0


def _extra_mean_scope() -> list[tuple[str, int, int, float]]:
    """Other Section 4.3 problems: 5Dx and 20Dx, sigma 0.002 and 0.08."""
    specs = (
        ("buckling", 4, (20, 80)),
        ("borehole", 8, (40, 160)),
        ("griewank", 20, (100, 400)),
        ("zakharov", 20, (100, 400)),
        ("dixon_price", 40, (200, 800)),
    )
    rows = []
    for problem, dim, sizes in specs:
        for n_train in sizes:
            for noise in SECTION_43_NOISES:
                if abs(float(noise)) < 1e-15:
                    raise RuntimeError("refusing sigma 0 on multi-D")
                rows.append((problem, dim, int(n_train), float(noise)))
    return rows


def _train_and_plot_extra_means() -> int:
    """Matched G0 vs L means for the other multi-D problems. One fit at a time."""
    if _check_matched_start() != 0:
        return 1
    trained_g0 = 0
    trained_l = 0
    for problem, dim, n_train, noise in _extra_mean_scope():
        if problem == "rosenbrock":
            raise RuntimeError("refusing rosenbrock loss curves")
        for seed in range(N_SEEDS):
            if not _read_l2_curve("multid", problem, dim, n_train, noise, seed, "G0"):
                points = _fit_one(problem, dim, n_train, noise, "G0", seed_index=seed)
                path = _write_l2_curve(
                    "multid", problem, dim, n_train, noise, seed, points, arm="G0"
                )
                trained_g0 += 1
                print(f"cached {path}", flush=True)
            if not _read_l2_curve("multid", problem, dim, n_train, noise, seed, "L"):
                points = _fit_one(
                    problem,
                    dim,
                    n_train,
                    noise,
                    "L",
                    seed_index=seed,
                    match_g0=True,
                )
                path = _write_l2_curve(
                    "multid", problem, dim, n_train, noise, seed, points, arm="L"
                )
                trained_l += 1
                print(f"cached {path}", flush=True)
    print(f"extra G0 trained: {trained_g0}", flush=True)
    print(f"extra matched L trained: {trained_l}", flush=True)
    cell_full: dict[str, list[bool]] = {}
    for problem, dim, n_train, noise in _extra_mean_scope():
        by_arm = {"G0": [], "L": []}
        for seed in range(N_SEEDS):
            for arm in ("G0", "L"):
                points = _read_l2_curve(
                    "multid", problem, dim, n_train, noise, seed, arm
                )
                if points:
                    by_arm[arm].append((seed, points))
        counts = ", ".join(f"{arm} {len(by_arm[arm])} seeds" for arm in ("G0", "L"))
        print(
            f"{problem} D={dim} N={n_train} sigma={noise:g} {counts}",
            flush=True,
        )
        cell_full.setdefault(problem, []).append(
            len(by_arm["G0"]) == N_SEEDS and len(by_arm["L"]) == N_SEEDS
        )
        png = L2_MEAN_MULTID / (
            f"{problem}_D{dim}_N{n_train}_{_noise_tag(noise)}"
            f"_init{INIT_INDEX}_g0_l_mean.png"
        )
        _plot_mean_pair(
            by_arm,
            png,
            f"{problem}  D={dim}  N={n_train}  $\\sigma$={noise:g}\n"
            f"init {INIT_INDEX}; {counts}",
            folder_name="iter_loss_g0_l_mean2",
        )
        print(f"wrote {png}", flush=True)
    complete = [name for name, flags in cell_full.items() if flags and all(flags)]
    print(f"problems with 10 seeds on every cell: {complete}", flush=True)
    print(f"folder: {L2_MEAN_MULTID}", flush=True)
    return 0


def _run_g0_l2() -> int:
    if _check_matched_start() != 0:
        return 1
    if _train_matched_l() != 0:
        return 1
    return _plot_l2_figures()


def main() -> int:
    sys.path.insert(0, str(BRIT))
    parser = argparse.ArgumentParser(description="G0, L, and P iteration-loss plots")
    parser.add_argument("--pair", required=True)
    parser.add_argument(
        "--multid-only",
        action="store_true",
        help="Skip 1D figures (multi-D output folders only).",
    )
    parser.add_argument(
        "--onedim-only",
        action="store_true",
        help="Skip multi-D figures.",
    )
    parser.add_argument(
        "--saved-only",
        action="store_true",
        help="Plot cached/saved curves only; do not retrain missing arms.",
    )
    parser.add_argument(
        "--problem",
        default=None,
        help="Optional problem name filter (e.g. buckling).",
    )
    args = parser.parse_args()
    if args.multid_only and args.onedim_only:
        parser.error("use at most one of --multid-only and --onedim-only")
    if args.pair == "g0-l-mean5":
        return _redraw_mean5()
    if args.pair == "g0-l-mean4":
        return _redraw_mean4()
    if args.pair == "g0-l-mean3":
        return _redraw_mean3()
    if args.pair == "g0-l-mean2-extra":
        return _train_and_plot_extra_means()
    if args.pair == "g0-l2-redraw":
        return _plot_l2_figures()
    if args.pair == "g0-l2":
        return _run_g0_l2()
    if args.pair == "g0-l-mean-fill-g0":
        return _retrain_missing_g0_multid()
    if args.pair == "g0-l-mean-fill":
        return _retrain_missing_l()
    if args.pair == "g0-l-mean":
        return _run_g0_l_mean()
    if args.pair not in PAIRS:
        parser.error(f"unknown pair {args.pair}")
    return _run_pair(
        args.pair,
        multid_only=args.multid_only,
        onedim_only=args.onedim_only,
        saved_only=args.saved_only,
        problem_filter=args.problem,
    )


if __name__ == "__main__":
    raise SystemExit(main())
