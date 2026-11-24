"""
Play-button: regenerate Overleaf regression UQ figures with MAP GP included.

Plots + tables only — does not train.

Paper arms: regression_original_results/benchmarks (+ logscale).
MAP arm:    regression_new_results/.../Gaussian_MAP(+_logscale).

Env: GPvPFN_Nov_26 (Cursor Play / this interpreter).

Outputs (LabPC):
  experiments_regression/plots_map_revised/
    benchmarks/          per-problem RRMSE/NIS/NCRPS PDF+PNG (+ LOO sibling)
    logscale/            buckling/zakharov log-scale comparison (+ MAP / MAP log)
    summary/             combined figures + MAP regression/timing .tex/.csv
    SIZE_CHECK.md        MediaBox / pixel size vs paper originals

Also copies into Project media when --copy-media is set (default on).
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from result_paths import new_results, original_results  # noqa: E402

UTILS = HERE / "experimental_utils"
NEW = new_results("regression")
ORIG = original_results("regression")
# Paper arms from original_results; MAP from new_results (only place it lives).
BENCH = ORIG / "benchmarks"
BENCH_NEW = NEW / "benchmarks"
LOG = ORIG / "logscale"
LOG_NEW = NEW / "logscale"
MAP_DIR = BENCH_NEW / "10_runs_logging_full_Gaussian_MAP"
MAP_LOG_DIR = LOG_NEW / "10_runs_logging_full_Gaussian_MAP_logscale"

OUT_ROOT = HERE / "plots_map_revised"
OUT_BENCH = OUT_ROOT / "benchmarks" / "plots_gpplus_comparison_map"
OUT_BENCH_LOO = OUT_ROOT / "benchmarks" / "plots_gpplus_comparison_map_LOO"
OUT_LOG = OUT_ROOT / "logscale" / "plots_gpplus_logscale_comparison_map"
OUT_SUMMARY = OUT_ROOT / "summary"

ORIG_VIOLIN = (
    original_results("regression")
    / "benchmarks"
    / "voilin_plots_comparison"
)
ORIG_COMPOSITE_PNG = Path(
    r"C:\Users\kianb\Repos\DATA BIN\results_IDETC\Saves\IDETC_results_old"
    r"\original_tables_and_figures_pngs"
)

MEDIA_DEFAULT = Path(
    r"C:\Users\kianb\AppData\Local\Cursor\AgentStores\cursor_agent_stores"
    r"\bc-c8709272-d3ff-4008-b7b3-96dbc75aa1e5\files\media\map-revised-figures"
)

PAPER_PROBLEMS = [
    "buckling",
    "borehole",
    "wing",
    "ackley",
    "griewank",
    "zakharov",
    "dixon_price",
    "rosenbrock",
]


def _mediabox(pdf: Path) -> tuple[float, float] | None:
    data = pdf.read_bytes()
    m = re.search(
        rb"/MediaBox\s*\[\s*([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*\]",
        data,
    )
    if not m:
        return None
    x0, y0, x1, y1 = (float(g) for g in m.groups())
    return (x1 - x0, y1 - y0)


def _png_size(path: Path) -> tuple[int, int] | None:
    try:
        from PIL import Image

        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def _require_map() -> list[str]:
    missing: list[str] = []
    if not MAP_DIR.is_dir():
        missing.append(str(MAP_DIR))
    else:
        n = len(list(MAP_DIR.rglob("*.json")))
        if n < 32:
            missing.append(f"{MAP_DIR} (only {n} json; expected >=32 cell dumps)")
    if not MAP_LOG_DIR.is_dir():
        missing.append(str(MAP_LOG_DIR))
    return missing


def _run(cmd: list[str]) -> None:
    print("\n>>>", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, cwd=str(HERE), check=True)


def _size_check(report: Path) -> None:
    lines = [
        "# MAP-revised figure size check vs originals",
        "",
        "Original pipeline figsize for benchmarks: `(12, 3 * n_rows)` with "
        "`dpi=200`, `bbox_inches='tight'` (unchanged).",
        "Log-scale keeps existing `fig_width_min=14` / `2.4 * n_models` rule.",
        "",
        "## Per-problem PDF MediaBox (points)",
        "",
        "| File | Original W×H | MAP-revised W×H | ΔW | ΔH |",
        "|---|---:|---:|---:|---:|",
    ]
    pairs = []
    if ORIG_VIOLIN.is_dir():
        for orig in sorted(ORIG_VIOLIN.glob("*_gpplus_comparison_*.pdf")):
            # Skip rastrigin (not in MAP suite / paper core).
            if "rastrigin" in orig.name.lower():
                continue
            rev = OUT_BENCH / orig.name
            if not rev.is_file():
                continue
            ob = _mediabox(orig)
            rb = _mediabox(rev)
            if not ob or not rb:
                continue
            pairs.append((orig.name, ob, rb))
            lines.append(
                f"| `{orig.name}` | {ob[0]:.1f}×{ob[1]:.1f} | "
                f"{rb[0]:.1f}×{rb[1]:.1f} | {rb[0] - ob[0]:+.1f} | {rb[1] - ob[1]:+.1f} |"
            )
    if not pairs:
        lines.append("| _(no overlapping PDFs found)_ | | | | |")

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Width can grow slightly vs 5-arm originals because MAP adds an x-axis arm "
            "and `bbox_inches='tight'` hugs longer tick labels; **figsize is unchanged**.",
            "- Height should stay near the original ~2-row stack (~400–420 pt).",
            "",
            "## Composite Overleaf PNGs (reference only)",
            "",
            "Archived composites under DATA BIN (not regenerated as montages; "
            "Overleaf uses per-problem panels):",
            "",
        ]
    )
    if ORIG_COMPOSITE_PNG.is_dir():
        for name in (
            "RRMSE_Figure1.png",
            "NIS_Figure2.png",
            "Rosenbrock_Figure3.png",
        ):
            p = ORIG_COMPOSITE_PNG / name
            sz = _png_size(p) if p.is_file() else None
            lines.append(f"- `{name}`: {sz[0]}×{sz[1]} px" if sz else f"- `{name}`: missing")
    lines.append("")
    lines.append("## Skipped figure families (no MAP results on LabPC)")
    lines.append("")
    lines.append("- Classification: no `*MAP*` under `classification_results/`.")
    lines.append("- BO: MAP not part of BO suite; leave BO revision figures as-is.")
    lines.append("- 1D A22 paper examples: no MAP 1D dumps.")
    lines.append("")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {report}")


def _copy_media(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for src_dir, rel in (
        (OUT_BENCH, "benchmarks"),
        (OUT_BENCH_LOO, "benchmarks_LOO"),
        (OUT_LOG, "logscale"),
        (OUT_SUMMARY, "summary"),
    ):
        if not src_dir.is_dir():
            continue
        target = dest / rel
        target.mkdir(parents=True, exist_ok=True)
        for png in src_dir.rglob("*.png"):
            shutil.copy2(png, target / png.name)
            n += 1
        for pdf in src_dir.rglob("*.pdf"):
            shutil.copy2(pdf, target / pdf.name)
            n += 1
    readme = dest / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# MAP-revised regression UQ figures",
                "",
                f"LabPC source: `{OUT_ROOT}`",
                "",
                "Arms: GP+, GP+ (MAP), GP+ (PE), PFN 2.5, PFN 2.0, GPyTorch "
                "(+ LOO / log-scale variants where applicable).",
                "",
                "Play: `experiments_regression/RUN_MAP_REVISED_PLOTS.py`",
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Copied {n} plot files + README -> {dest}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--copy-media",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Copy PDF/PNG into Project media/map-revised-figures (default: on).",
    )
    parser.add_argument(
        "--media-dir",
        type=Path,
        default=MEDIA_DEFAULT,
        help="Project media destination.",
    )
    parser.add_argument(
        "--skip-loo",
        action="store_true",
        help="Skip LOO benchmark plot set.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Only rebuild plot_summary (after per-problem plots exist).",
    )
    args = parser.parse_args()

    missing = _require_map()
    if missing:
        print("MAP results missing — not starting training.")
        for m in missing:
            print(f"  MISSING: {m}")
        print(
            "To train MAP (only if Kian hits Play / says go):\n"
            "  conda activate GPvPFN_Nov_26\n"
            "  cd experiments_regression\n"
            "  python run_all.py --rerun --models map --sections benchmarks logscale "
            "--no-plot --no-trainer-logs"
        )
        return 2

    py = sys.executable
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    if not args.summary_only:
        map_extra = f"GP+ (MAP)={MAP_DIR}"
        bench_cmd = [
            py,
            str(UTILS / "IDETC_plot_gpplus_comparison.py"),
            "--root",
            str(BENCH),
            "--extra_gp",
            map_extra,
            "--also_png",
            "--problems",
            *PAPER_PROBLEMS,
            "--out_no_loo",
            str(OUT_BENCH),
            "--out_loo",
            str(OUT_BENCH_LOO),
            "--only",
            "no_loo" if args.skip_loo else "both",
        ]
        _run(bench_cmd)

        # Logscale: MAP linear (from benchmarks) + MAP log (from logscale).
        # Prefer new_results logscale when present; fall back to original log MLE.
        orig_log = original_results("regression") / "logscale"
        gp_log = LOG / "10_runs_logging_full_Gaussian_logscale"
        if not gp_log.is_dir():
            gp_log = orig_log / "10_runs_logging_full_Gaussian_logscale"
        pe_log = LOG / "10_runs_logging_full_PE_logscale"
        if not pe_log.is_dir():
            pe_log = orig_log / "10_runs_logging_full_PE_logscale"
        gy_log = LOG / "10_runs_gpytorch_corrected_LBFGS_logscale"
        if not gy_log.is_dir():
            gy_log = orig_log / "10_runs_gpytorch_corrected_LBFGS_logscale"

        log_cmd = [
            py,
            str(UTILS / "IDETC_plot_gpplus_logscale_comparison.py"),
            "--root",
            str(LOG if LOG.is_dir() else orig_log),
            "--gp_dir",
            str(BENCH / "10_runs_logging_full_Gaussian"),
            "--pe_dir",
            str(BENCH / "10_runs_logging_full_PE"),
            "--loo_dir",
            str(BENCH / "10_runs_logging_full_Gaussian_LOO"),
            "--gp_log_dir",
            str(gp_log),
            "--pe_log_dir",
            str(pe_log),
            "--gpytorch_dir",
            str(BENCH / "10_runs_gpytorch"),
            "--gpytorch_log_dir",
            str(gy_log),
            "--tabpfn_v25_dir",
            str(BENCH / "10_runs_PFN_V2.5"),
            "--tabpfn_v2_dir",
            str(BENCH / "10_runs_PFN_V2.0"),
            "--extra_gp",
            f"GP+ (MAP)={MAP_DIR}",
            "--extra_gp",
            f"GP+ (MAP log)={MAP_LOG_DIR}",
            "--also_png",
            "--only",
            "core",
            "--out",
            str(OUT_LOG),
            "--problems",
            "buckling",
            "zakharov",
        ]
        _run(log_cmd)

    # Combined summary: paper archives + MAP from new_results (plot_summary wires MAP).
    _run([py, str(HERE / "plot_summary.py"), "--source", "paper", "--per-problem-plots"])
    src_summary = ORIG / "summary"
    OUT_SUMMARY.mkdir(parents=True, exist_ok=True)
    for name in (
        "regression_final.pdf",
        "regression_final.png",
        "regression_logscale_final.png",
        "regression_summary.md",
        "regression_summary.csv",
        "regression_results_table.tex",
        "regression_timing_table.tex",
    ):
        src = src_summary / name
        if src.is_file():
            shutil.copy2(src, OUT_SUMMARY / name)
            print(f"Copied {src.name} -> {OUT_SUMMARY}")

    # Explicit MAP-inclusive IDETC LaTeX tables (median + mean + timing).
    table_dir = OUT_SUMMARY / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    _run(
        [
            py,
            str(UTILS / "IDETC_create_tables.py"),
            "--root",
            str(BENCH),
            "--gpytorch_dir",
            str(BENCH / "10_runs_gpytorch"),
            "--extra_model",
            f"GP+ (MAP)={MAP_DIR}",
            "--regression_out",
            str(table_dir / "regression_results_table_map.tex"),
            "--regression_mean_out",
            str(table_dir / "regression_results_table2_map.tex"),
            "--timing_out",
            str(table_dir / "timing_table_map.tex"),
            "--only",
            "both",
        ]
    )

    _size_check(OUT_ROOT / "SIZE_CHECK.md")

    # Manifest of regenerated files
    man = OUT_ROOT / "MANIFEST.txt"
    paths = sorted(p for p in OUT_ROOT.rglob("*") if p.is_file())
    man.write_text("\n".join(str(p) for p in paths) + "\n", encoding="utf-8")
    print(f"Manifest: {len(paths)} files -> {man}")

    if args.copy_media:
        _copy_media(args.media_dir)

    print("\nDone. Open LabPC folder:")
    print(f"  {OUT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
