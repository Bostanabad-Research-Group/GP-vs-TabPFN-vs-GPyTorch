"""Overleaf filenames and --docs docs3 resolution for ablation table generators."""

from __future__ import annotations

from pathlib import Path

DOCS3 = Path(__file__).resolve().parent / "docs3"

# Overleaf includes (experiments_brittleness/docs3/).
MEDIAN_ABLATION_OUTPUT: dict[tuple[str, str], str] = {
    ("1d", "median"): "ablation_single.tex",
    ("1d", "mean"): "ablation_single_mean.tex",
    ("md", "median"): "ablation_multi.tex",
    ("md", "mean"): "ablation_multi_mean.tex",
}

SUMMARY_OUTPUT: dict[tuple[str, str, str], str] = {
    ("1d", "nugget", "median"): "ablation_single_nugget.tex",
    ("md", "nugget", "median"): "ablation_multi_nugget.tex",
    ("1d", "noise", "median"): "ablation_single_noise.tex",
    ("md", "noise", "median"): "ablation_multi_noise.tex",
    ("1d", "noise", "mean"): "ablation_single_noise_mean.tex",
    ("md", "noise", "mean"): "ablation_multi_noise_mean.tex",
}


def is_docs3(docs: Path) -> bool:
    return docs.resolve() == DOCS3.resolve()


def resolve_docs_arg(
    path: Path | None,
    aggregate: str,
    *,
    docs: Path,
    docs2: Path,
) -> Path:
    if path is None:
        return docs if aggregate == "median" else docs2
    if path.name == "docs3":
        return DOCS3
    resolved = path.resolve() if path.is_absolute() else (docs.parent / path).resolve()
    if resolved == DOCS3.resolve():
        return DOCS3
    return resolved


def median_ablation_filename(docs: Path, dim: str, aggregate: str) -> str:
    if is_docs3(docs):
        return MEDIAN_ABLATION_OUTPUT[(dim, aggregate)]
    suffix = "medians" if aggregate == "median" else "means"
    stem = "ablation_onedim" if dim == "1d" else "ablation_multid"
    return f"{stem}_{suffix}.tex"


def summary_ablation_filename(
    docs: Path, dim: str, column: str, aggregate: str
) -> str | None:
    if is_docs3(docs):
        if column == "nugget" and aggregate != "median":
            return None
        return SUMMARY_OUTPUT[(dim, column, aggregate)]
    stem = f"init_nugget_summary_{'onedim2' if dim == '1d' else 'multid2'}"
    if column == "noise":
        stem += "_noise"
    if aggregate == "mean":
        return f"{stem}_mean.tex"
    return f"{stem}.tex"