"""Init / nugget summary tables from saved fullbench JSON.

Reads the two fullbench folders. Writes, under experiments_brittleness/docs:
init_nugget_summary_onedim2.tex and init_nugget_summary_multid2.tex (nugget),
init_nugget_summary_onedim2_noise.tex and init_nugget_summary_multid2_noise.tex
(learned noise std on the scale of the Noise column).
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(r"C:\Users\kianb\Repos\GP-vs-TabPFN-vs-GPyTorch")
ROOT = REPO / "experiments_brittleness" / "results"
DOCS = REPO / "experiments_brittleness" / "docs"
ONED = ROOT / "onedim_fullbench_20261123_165005"
MULT = ROOT / "multid_fullbench_20261123_165005"

# 1D is the short ladder. P is the full arm (same behavior as LSI, which is not printed).
ARMS_1D = [
    ("G0", "G0"),
    ("L", "L"),
    ("LS", "LS"),
    ("P", "P"),
]
ARMS_MD = [("G0", "G0"), ("L", "L"), ("LS", "LS"), ("P", "P")]

ORDER_1D = [
    "chirp",
    "damped_sine",
    "discontinuity",
    "localized_bump",
    "triangle_wave",
]
ORDER_MD = [
    ("buckling", 4),
    ("borehole", 8),
    ("wing", 10),
    ("ackley", 20),
    ("griewank", 20),
    ("zakharov", 20),
    ("ackley", 40),
    ("dixon_price", 40),
]
NAMES = {
    "chirp": "chirp",
    "damped_sine": "damped sine",
    "discontinuity": "discontinuity",
    "localized_bump": "localized bump",
    "triangle_wave": "triangle wave",
    "buckling": "Buckling",
    "borehole": "Borehole",
    "wing": "Wing Weight",
    "ackley": "Ackley",
    "griewank": "Griewank",
    "zakharov": "Zakharov",
    "dixon_price": "Dixon-Price",
}
BAND = 0.001
NOTE_HEAD = (
    r"Count $N/16$ is the median over seeds of how many of the 16 restarts have "
    r"$|\mathrm{NLL}-\min\mathrm{NLL}|\le 0.001$. "
    r"NLL is median$\pm$std over the 10 seeds of the selected (lowest-NLL) restart's "
    r"train NLL. "
)
NOTE_NUGGET = NOTE_HEAD + (
    r"Nugget is median$\pm$std over the 10 seeds of the selected (lowest-NLL) restart's "
    r"trained noise variance, in standardized-$y$ units for every arm. "
    r"RRMSE is the median selected-best."
)
NOTE_NOISE = NOTE_HEAD + (
    r"$\hat\sigma/\sigma_y$ is median$\pm$std over the 10 seeds of the selected (lowest-NLL) "
    r"restart's learned noise std, $\sqrt{\text{nugget}}\cdot\mathrm{std}(y_{\text{train}})$, "
    r"divided by the std of the noiseless test targets. "
    r"The data noise is Noise $\times$ that std, so a perfect fit reads the Noise column. "
    r"RRMSE is the median selected-best."
)
COLUMNS = {
    "nugget": ("nugget", "nuggets", NOTE_NUGGET),
    "noise": (r"$\hat\sigma/\sigma_y$", "noise_fracs", NOTE_NOISE),
}
_CLEAN_STD = {}


def clean_test_std(problem, dim, n_train):
    """Std of the noiseless test targets; the data noise is a fraction of this."""
    key = (problem, dim, n_train)
    if key not in _CLEAN_STD:
        brit = REPO / "experiments_brittleness"
        for p in (str(REPO / "experiments_regression"), str(REPO), str(brit)):
            if p not in sys.path:
                sys.path.insert(0, p)
        from data import load_fold

        train_size = int(round(float(n_train) / float(dim)))
        fold = load_fold(problem, int(dim), train_size, 0.0, 0)
        _CLEAN_STD[key] = float(fold.y_test.std().item())
    return _CLEAN_STD[key]


def _finite(v):
    if v is None:
        return False
    try:
        x = float(v)
    except (TypeError, ValueError):
        return False
    return math.isfinite(x)


def _first(*vals):
    for v in vals:
        if v is not None:
            return v
    return None


def fmt(v):
    """Three significant figures. A value that would print as 1 is shown as 1.001."""
    if v is None:
        return "--"
    v = float(v)
    s = f"{v:.3g}"
    if "e" not in s.lower() and "." not in s:
        return f"{v:.3f}"
    return s


def _tidy_exp(s):
    if "e" not in s.lower():
        return s
    mant, exp = s.lower().split("e")
    if "." in mant:
        mant = mant.rstrip("0").rstrip(".")
    return f"{mant}e{int(exp)}"


def fmt_compact(v):
    """Two significant figures. Tiny values use 1.9e-4, not 0.00019 or 1 x 10^-4."""
    if v is None:
        return "--"
    v = float(v)
    if v == 0:
        return "0"
    av = abs(v)
    if av < 1e-3 or av >= 1e4:
        return _tidy_exp(f"{v:.1e}")
    s = f"{v:.2g}"
    if "e" in s.lower():
        return _tidy_exp(s)
    if "." in s and len(s.split(".")[1]) > 3:
        return _tidy_exp(f"{v:.1e}")
    return s


def fmt_n(v):
    if v is None:
        return "--"
    v = float(v)
    if v == int(v):
        return str(int(v))
    return f"{v:g}"


def fmt_n_dx(n, dim):
    if n is None or not dim:
        return fmt_n(n)
    ratio = float(n) / float(dim)
    if abs(ratio - round(ratio)) < 1e-6:
        return rf"${int(round(ratio))}D_x$"
    return fmt_n(n)


def fmt_noise(v):
    if v is None:
        return "--"
    v = float(v)
    if v == 0:
        return "0"
    return f"{v:g}"


def fmt_count(v):
    if v is None:
        return "--"
    v = float(v)
    if v == int(v):
        return f"{int(v)}/16"
    return f"{v:g}/16"


def fmt_pm(xs):
    xs = [float(v) for v in xs if _finite(v)]
    if not xs:
        return "--"
    mid = statistics.median(xs)
    if len(xs) < 2:
        return fmt_compact(mid)
    sd = statistics.stdev(xs)
    return f"{fmt_compact(mid)}+/-{fmt_compact(sd)}"


def load(folder, arms):
    wanted = {cfg for _, cfg in arms}
    groups = defaultdict(list)
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    for path in folder.glob("*.json"):
        if path.name.startswith("_"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("status") != "ok":
            continue
        cell = data.get("cell") or {}
        cfg = cell.get("config_id")
        if cfg not in wanted:
            continue
        summary = data.get("summary") or {}
        restarts = data.get("restarts") or []
        finite_nll = []
        nlls = []
        for restart in restarts:
            nll = restart.get("nll")
            if _finite(nll):
                nlls.append(float(nll))
                finite_nll.append(float(nll))
        n_close = None
        if finite_nll:
            best = min(finite_nll)
            n_close = sum(1 for x in finite_nll if abs(x - best) <= BAND)
        selected = next((r for r in restarts if r.get("is_selected_best")), None)
        if selected is None:
            finite = [r for r in restarts if _finite(r.get("nll"))]
            selected = min(finite, key=lambda r: float(r["nll"])) if finite else None
        selected_nugget = selected.get("noise") if selected else None
        selected_nll = _first(summary.get("best_nll"), summary.get("selected_nll"))
        if not _finite(selected_nll) and selected is not None:
            selected_nll = selected.get("nll")
        key = (
            cell.get("problem"),
            cell.get("dimensions"),
            _first(cell.get("n_train"), cell.get("train_size")),
            cell.get("noise"),
        )
        groups[key].append(
            {
                "cfg": cfg,
                "n_close": n_close,
                "rrmse": _first(summary.get("rrmse_best"), summary.get("selected_rrmse")),
                "selected_nll": selected_nll,
                "selected_nugget": selected_nugget,
                "y_train_std": (summary.get("train_eval_metrics") or {}).get("y_train_std"),
            }
        )
    if not groups:
        raise RuntimeError(f"no cells in {folder}")
    return groups


def _arm_stats(seeds):
    counts = [s["n_close"] for s in seeds if s["n_close"] is not None]
    rrmses = [s["rrmse"] for s in seeds if _finite(s["rrmse"])]
    nlls = [s["selected_nll"] for s in seeds if _finite(s.get("selected_nll"))]
    nuggets = [s["selected_nugget"] for s in seeds if _finite(s["selected_nugget"])]
    noise_fracs = [s["noise_frac"] for s in seeds if _finite(s.get("noise_frac"))]
    return {
        "count": statistics.median(counts) if counts else None,
        "rrmse": statistics.median(rrmses) if rrmses else None,
        "nlls": nlls,
        "nuggets": nuggets,
        "noise_fracs": noise_fracs,
        "n_seeds": len(seeds),
    }


def attach_noise_fraction(groups):
    for (prob, dim, n, _noise), seeds in groups.items():
        ref = clean_test_std(prob, dim, n)
        for s in seeds:
            nug, ystd = s["selected_nugget"], s["y_train_std"]
            if _finite(nug) and _finite(ystd) and ref > 0:
                s["noise_frac"] = math.sqrt(float(nug)) * float(ystd) / ref
    return groups


def table_tex(groups, arms, order, caption, label, column="nugget"):
    col_head, col_key, note = COLUMNS[column]
    by_key = defaultdict(dict)
    for (prob, dim, n, noise), seeds in groups.items():
        per_cfg = defaultdict(list)
        for seed in seeds:
            per_cfg[seed["cfg"]].append(seed)
        by_key[(prob, dim, n, noise)] = {
            cfg: _arm_stats(items) for cfg, items in per_cfg.items()
        }

    rank = {key: i for i, key in enumerate(order)}

    def sort_key(key):
        prob, dim, n, noise = key
        if order and isinstance(order[0], tuple):
            primary = rank.get((prob, dim), len(order))
        else:
            primary = rank.get(prob, len(order))
        return (primary, str(prob), dim or 0, n or 0, noise if noise is not None else 0)

    keys = sorted(by_key, key=sort_key)
    spec = "@{}lccc" + "c" * (4 * len(arms)) + "@{}"
    lines = [
        r"% Required in main preamble: \usepackage{booktabs,graphicx}",
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
        r"\begingroup",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{" + spec + "}",
        r"\toprule",
    ]
    top = ["Problem", "$N$", r"$D_x$", "Noise"]
    top += [rf"\multicolumn{{4}}{{c}}{{{lab}}}" for lab, _ in arms]
    lines.append(" & ".join(top) + r" \\")
    rules = []
    for i in range(len(arms)):
        a = 5 + 4 * i
        b = a + 3
        rules.append(rf"\cmidrule(lr){{{a}-{b}}}")
    lines.append("".join(rules))
    sub = ["", "", "", ""]
    for _ in arms:
        sub += ["$N/16$", "RRMSE", "NLL", col_head]
    lines.append(" & ".join(sub) + r" \\")
    lines.append(r"\midrule")

    prev = None
    prev_n = object()
    row_in_block = 0
    odd_pools = []
    for key in keys:
        prob, dim, n, noise = key
        block = (prob, dim)
        if prev is not None and block != prev:
            lines.append(r"\midrule")
            prev_n = object()
            row_in_block = 0
        prev = block
        stats = by_key[key]
        rrmse_vals = [
            stats[cfg]["rrmse"]
            for _, cfg in arms
            if cfg in stats and stats[cfg]["rrmse"] is not None
        ]
        best_r = min(rrmse_vals) if rrmse_vals else None

        def rrmse_cell(v):
            s = fmt(v)
            if best_r is not None and v is not None and s == fmt(best_r):
                return r"\textbf{" + s + "}"
            return s

        show_nd = n != prev_n
        prev_n = n
        prob_cell = NAMES.get(prob, str(prob).replace("_", " ")) if row_in_block == 0 else ""
        n_cell = fmt_n_dx(n, dim) if show_nd else ""
        d_cell = fmt_n(dim) if show_nd else ""
        row_in_block += 1
        cells = [prob_cell, n_cell, d_cell, fmt_noise(noise)]
        for lab, cfg in arms:
            st = stats.get(cfg)
            if st is None:
                cells += ["--", "--", "--", "--"]
                continue
            cells.append(fmt_count(st["count"]))
            cells.append(rrmse_cell(st["rrmse"]))
            cells.append(fmt_pm(st["nlls"]))
            cells.append(fmt_pm(st[col_key]))
            if len(st["nlls"]) != 10 or len(st[col_key]) != 10 or st["n_seeds"] != 10:
                odd_pools.append(
                    (prob, dim, n, noise, lab, st["n_seeds"], len(st["nlls"]), len(st[col_key]))
                )
        lines.append(" & ".join(cells) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\endgroup",
        r"\par\smallskip",
        r"{\footnotesize\raggedright " + note + r"\par}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines), len(keys), odd_pools


def _check(path, text):
    for bad in ("PNSC", "LSI"):
        if bad in text:
            raise SystemExit(f"{path.name} contains {bad}")
    if r"\multicolumn" in text and r"\\" in text.split(r"\multicolumn", 1)[-1]:
        # Row breaks are allowed after a multicolumn, not inside its braces.
        for chunk in text.split(r"\multicolumn")[1:]:
            brace = chunk.split("}", 3)
            # \multicolumn{4}{c}{LABEL}
            if len(brace) < 3:
                continue
            inside = brace[2]
            if r"\\" in inside:
                raise SystemExit(f"{path.name} has a line break inside a multicolumn")


def without_zero_noise(groups):
    kept = {}
    for key, seeds in groups.items():
        prob, noise = key[0], key[3]
        if prob == "rosenbrock":
            continue
        if noise is not None and float(noise) == 0.0:
            continue
        kept[key] = seeds
    return kept


def keep_multid_only(groups):
    """Drop stray cells (e.g. 1D LS written into the multi-D results folder)."""
    allowed = {(p, d) for p, d in ORDER_MD}
    return {k: v for k, v in groups.items() if (k[0], k[1]) in allowed}


def main():
    oned = attach_noise_fraction(load(ONED, ARMS_1D))
    mult = attach_noise_fraction(
        keep_multid_only(without_zero_noise(load(MULT, ARMS_MD)))
    )
    jobs = [
        (
            oned,
            ARMS_1D,
            ORDER_1D,
            r"1D init and nugget summary. Each arm: $N/16$, selected-best RRMSE, NLL, nugget.",
            "tab:init-nugget-onedim",
            DOCS / "init_nugget_summary_onedim2.tex",
            "nugget",
        ),
        (
            mult,
            ARMS_MD,
            ORDER_MD,
            r"Multi-D init and nugget summary. Each arm: $N/16$, selected-best RRMSE, NLL, nugget.",
            "tab:init-nugget-multid",
            DOCS / "init_nugget_summary_multid2.tex",
            "nugget",
        ),
        (
            oned,
            ARMS_1D,
            ORDER_1D,
            r"1D init and learned-noise summary. Each arm: $N/16$, selected-best RRMSE, NLL, "
            r"learned noise std relative to the output std.",
            "tab:init-noise-onedim",
            DOCS / "init_nugget_summary_onedim2_noise.tex",
            "noise",
        ),
        (
            mult,
            ARMS_MD,
            ORDER_MD,
            r"Multi-D init and learned-noise summary. Each arm: $N/16$, selected-best RRMSE, NLL, "
            r"learned noise std relative to the output std.",
            "tab:init-noise-multid",
            DOCS / "init_nugget_summary_multid2_noise.tex",
            "noise",
        ),
    ]
    for groups, arms, order, caption, label, path, column in jobs:
        text, n_rows, odd = table_tex(groups, arms, order, caption, label, column)
        _check(path, text)
        path.write_text(text, encoding="utf-8")
        print(f"Wrote {path} ({n_rows} rows)")
        if odd:
            print(f"  rows whose pool is not 10 seeds: {len(odd)}")
            for item in odd[:12]:
                prob, dim, n, noise, lab, n_seeds, n_nll, n_nug = item
                print(
                    f"    {prob} D{dim} N{n} noise {noise} {lab}: "
                    f"seeds={n_seeds} nll={n_nll} nugget={n_nug}"
                )
            if len(odd) > 12:
                print(f"    ... {len(odd) - 12} more")


if __name__ == "__main__":
    main()
