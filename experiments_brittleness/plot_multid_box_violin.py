"""Multi-D 3-panel box and violin figures from saved fullbench JSON.

Arms: G0, L, LS, P.
Train NLL uses every init. Test RRMSE and test NIS use the selected best
per seed. Reads JSON only. Does not train.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = ["G0", "L", "LS", "P"]
COLORS = {
    "G0": "#4C78A8",
    "L": "#B279A2",
    "LS": "#E45756",
    "P": "#54A24B",
}
PANEL_SPECS = [
    ("nll", "Train NLL across inits\n(lower better)"),
    ("rrmse", "Test RRMSE\n(selected best / seed)"),
    ("nis", "Test NIS\n(selected best / seed)"),
]
OUT_NAME = "box_violin_G0_L_LS_P"
BLOCKED = {
    "iter_loss_g0_l",
    "iter_loss_g0_l_mean",
    "iter_loss_g0_l_mean2",
    "iter_loss_g0_l_mean3",
    "iter_loss_g0_l_mean4",
    "iter_loss_g0_l_mean5",
    "iter_loss_g0_l2",
    "iter_loss_g0_p",
    "iter_loss_g0_l_p",
    "iter_loss_g0_l_ls_p",
    "iter_loss_g0_l_ls_s_p",
}


def _noise_tag(noise: float) -> str:
    if abs(noise) < 1e-15:
        return "sigma0"
    if abs(noise - 0.002) < 1e-15:
        return "sigma0p002"
    if abs(noise - 0.08) < 1e-15:
        return "sigma0p08"
    return f"sigma{noise:g}".replace(".", "p")


def _empty_bag() -> dict:
    return {arm: {"nll": [], "rrmse": [], "nis": []} for arm in ARMS}


def _assert_out(path: Path) -> None:
    parts = set(path.parts)
    if OUT_NAME not in parts:
        raise RuntimeError(f"refusing to write outside {OUT_NAME}: {path}")
    if parts & BLOCKED:
        raise RuntimeError(f"refusing to write an existing plot folder: {path}")
    if "fullbench" in str(path):
        raise RuntimeError(f"refusing to write a result JSON: {path}")


def _ingest(results: Path) -> dict[tuple, dict]:
    groups: dict[tuple, dict] = {}
    n_files = 0
    n_skip = 0
    for path in sorted(results.glob("*_cfg*.json")):
        n_files += 1
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            n_skip += 1
            continue
        cell = payload.get("cell") or {}
        arm = cell.get("config_id")
        if arm not in COLORS:
            continue
        if payload.get("status") != "ok":
            continue
        problem = str(cell.get("problem") or "")
        try:
            dim = int(cell.get("dimensions"))
            n_train = int(cell.get("n_train"))
            noise = float(cell.get("noise"))
        except (TypeError, ValueError):
            n_skip += 1
            continue
        if abs(noise) < 1e-15:
            continue
        key = (problem, dim, n_train, noise)
        bag = groups.setdefault(key, _empty_bag())
        summary = payload.get("summary") or {}
        if summary.get("selected_rrmse") is not None:
            bag[arm]["rrmse"].append(float(summary["selected_rrmse"]))
        if summary.get("selected_nis") is not None:
            bag[arm]["nis"].append(float(summary["selected_nis"]))
        for restart in payload.get("restarts") or []:
            if restart.get("nll") is None:
                continue
            try:
                value = float(restart["nll"])
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                bag[arm]["nll"].append(value)
    print(f"scanned {n_files} json, skipped {n_skip}, groups {len(groups)}", flush=True)
    return groups


def _series(bag: dict, metric: str) -> list[np.ndarray]:
    out = []
    for arm in ARMS:
        vals = [v for v in bag[arm][metric] if np.isfinite(v)]
        out.append(np.asarray(vals, dtype=float))
    return out


def _style_axes(ax, ylabel: str) -> None:
    ax.set_xticks(range(1, len(ARMS) + 1))
    ax.set_xticklabels(ARMS, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)


def _draw_box(ax, bag, metric: str, ylabel: str) -> None:
    series = _series(bag, metric)
    data = [s if s.size else np.array([np.nan]) for s in series]
    bp = ax.boxplot(
        data,
        positions=list(range(1, len(ARMS) + 1)),
        widths=0.55,
        patch_artist=True,
        showfliers=True,
        flierprops=dict(
            marker="o",
            markersize=3.5,
            alpha=0.45,
            markerfacecolor="#444444",
            markeredgecolor="none",
        ),
        medianprops=dict(color="black", linewidth=1.4),
        whiskerprops=dict(color="#333333", linewidth=1.0),
        capprops=dict(color="#333333", linewidth=1.0),
        boxprops=dict(linewidth=1.0, edgecolor="#333333"),
    )
    for patch, arm in zip(bp["boxes"], ARMS):
        patch.set_facecolor(COLORS[arm])
        patch.set_alpha(0.75)
    _style_axes(ax, ylabel)


def _draw_violin(ax, bag, metric: str, ylabel: str) -> None:
    series = _series(bag, metric)
    positions = []
    plot_data = []
    plot_arms = []
    for i, (arm, values) in enumerate(zip(ARMS, series), start=1):
        if values.size < 2:
            if values.size == 1:
                ax.scatter(
                    [i],
                    values,
                    s=28,
                    c=COLORS[arm],
                    zorder=3,
                    edgecolors="none",
                )
            continue
        positions.append(i)
        plot_data.append(values)
        plot_arms.append(arm)
    if plot_data:
        parts = ax.violinplot(
            plot_data,
            positions=positions,
            widths=0.7,
            showmeans=False,
            showmedians=True,
            showextrema=True,
        )
        for body, arm in zip(parts["bodies"], plot_arms):
            body.set_facecolor(COLORS[arm])
            body.set_edgecolor("#333333")
            body.set_alpha(0.75)
        for key in ("cbars", "cmins", "cmaxes", "cmedians"):
            if key in parts and parts[key] is not None:
                parts[key].set_color("#222222")
                parts[key].set_linewidth(1.0)
        rng = np.random.default_rng(0)
        for i, arm, values in zip(positions, plot_arms, plot_data):
            jitter = (rng.random(len(values)) - 0.5) * 0.12
            ax.scatter(
                np.full(len(values), i) + jitter,
                values,
                s=6,
                alpha=0.25,
                c=COLORS[arm],
                edgecolors="none",
                zorder=2,
            )
    _style_axes(ax, ylabel)
    if not any(s.size for s in series):
        ax.set_ylim(-0.05, 1.05)


def _plot(bag, problem, dim, n_train, noise, out_path: Path, style: str) -> None:
    _assert_out(out_path)
    draw = _draw_box if style == "box" else _draw_violin
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.7), constrained_layout=True)
    for ax, (metric, ylabel) in zip(axes, PANEL_SPECS):
        draw(ax, bag, metric, ylabel)
    kind = "box-and-whisker" if style == "box" else "violin"
    fig.suptitle(
        f"{problem} D={dim} N={n_train} σ={noise:g} — {kind} | "
        "NLL (all inits×seeds) | RRMSE/NIS (selected best×seeds)",
        fontsize=10,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    print("wrote", out_path, flush=True)


def main() -> int:
    root = Path(__file__).resolve().parent
    results = root / "results" / "multid_fullbench_20261123_165005"
    out_root = root / "plots_multid_ablation" / "figures" / OUT_NAME
    groups = _ingest(results)
    written = 0
    problems = []
    for problem, dim, n_train, noise in sorted(groups):
        bag = groups[(problem, dim, n_train, noise)]
        if not any(bag[arm][metric] for arm in ARMS for metric in ("nll", "rrmse", "nis")):
            continue
        problems.append(problem)
        tag = _noise_tag(noise)
        stem = (
            f"{problem}_D{dim}_N{n_train}_{tag}"
            f"_nll_rrmse_nis_G0_L_LS_P"
        )
        for style in ("box", "violin"):
            folder = out_root / f"{style}_3panel"
            path = folder / f"{stem}_{style}.png"
            _plot(bag, problem, dim, n_train, noise, path, style)
            written += 1
    print(f"figures {written}", flush=True)
    print(f"problems {sorted(set(problems))}", flush=True)
    print(f"folder {out_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
