import argparse
import json
import statistics
import sys
from pathlib import Path
from collections import defaultdict

REPO = Path(__file__).resolve().parent
ROOT = REPO / "experiments_brittleness" / "results"
DOCS = REPO / "experiments_brittleness" / "docs"
DOCS2 = REPO / "experiments_brittleness" / "docs2"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments_brittleness.problem_display import problem_tex_name  # noqa: E402
from experiments_brittleness.ablation_docs import (  # noqa: E402
    median_ablation_filename,
    resolve_docs_arg,
)
ONED = ROOT / "onedim_fullbench_20261123_165005"
MULT = ROOT / "multid_fullbench_20261123_165005"

# Display label -> config_id in the JSON. LI is the paper name for PNSC.
ARMS_1D = [("G0", "G0"), ("S", "S"), ("I", "I"), ("L", "L"), ("LS", "LS"), ("LI", "PNSC"), ("P", "P")]
ARMS_MD = [("G0", "G0"), ("L", "L"), ("LS", "LS"), ("P", "P")]


def _first(*vals):
    for v in vals:
        if v is not None:
            return v
    return None


def load(folder):
    rows = []
    if not folder.is_dir():
        raise FileNotFoundError(f"results folder not found: {folder}")
    for p in folder.glob("*.json"):
        if p.name.startswith("_"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("status") != "ok":
            continue
        c, s = d.get("cell") or {}, d.get("summary") or {}
        rows.append((
            c.get("problem"),
            c.get("dimensions"),
            _first(c.get("n_train"), c.get("train_size")),
            c.get("noise"),
            c.get("config_id"),
            _first(s.get("rrmse_best"), s.get("selected_rrmse")),
            _first(s.get("nis_best"), s.get("selected_nis")),
            s.get("wall_s"),
        ))
    if not rows:
        raise RuntimeError(f"no ok cells in {folder}")
    return rows


def _clean(xs):
    return [float(v) for v in xs if v is not None]


def aggregate_fn(name):
    if name == "median":
        return lambda xs: statistics.median(xs) if xs else None
    if name == "mean":
        return lambda xs: statistics.mean(xs) if xs else None
    raise ValueError(f"unknown aggregate: {name}")


def fmt(v):
    """Three significant figures. Use .3f when .3g drops needed precision (0.7→0.700, 1→1.001)."""
    if v is None:
        return "--"
    v = float(v)
    s = f"{v:.3g}"
    if "e" in s.lower():
        return s
    if "." not in s:
        return f"{v:.3f}"
    _whole, frac = s.split(".", 1)
    if len(frac) == 1:
        if 0 < abs(v) < 1:
            return f"{v:.3f}"
        if 1 <= abs(v) < 10:
            return f"{v:.2f}"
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




def table_tex(rows, arms, caption, label, notes, agg):
    labels = [lab for lab, _ in arms]
    ids = {lab: cfg for lab, cfg in arms}
    g = defaultdict(lambda: defaultdict(list))
    for prob, dim, n, noise, cfg, r, nis, t in rows:
        if cfg not in ids.values():
            continue
        g[(prob, dim, n, noise)][cfg].append((r, nis, t))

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
        r"\begin{tabular}{@{}lccc" + "c" * len(arms) + r"@{}}",
        r"\toprule",
        "Problem & $N$ & $D_x$ & Noise & " + " & ".join(labels) + r" \\",
        r"\midrule",
    ]
    keys = sorted(g, key=lambda k: (str(k[0]), k[1] or 0, k[2] or 0, k[3] or 0))
    prev_block = None
    prev_n = object()
    row_in_block = 0
    for key in keys:
        prob, dim, n, noise = key
        block = (prob, dim)
        if prev_block is not None and block != prev_block:
            lines.append(r"\midrule")
            prev_n = object()
            row_in_block = 0
        prev_block = block
        cells = {}
        for lab, cfg in arms:
            items = g[key][cfg]
            cells[lab] = (
                agg(_clean([i[0] for i in items])),
                agg(_clean([i[1] for i in items])),
                agg(_clean([i[2] for i in items])),
            )

        def best(metric):
            vals = [cells[a][metric] for a in labels if cells[a][metric] is not None]
            return min(vals) if vals else None

        br, bn, bt = best(0), best(1), best(2)

        def cell(v, best_v):
            s = fmt(v)
            if best_v is not None and v is not None and s == fmt(best_v):
                return r"\textbf{" + s + "}"
            return s

        bits = [
            f"{cell(r, br)} / {cell(nis, bn)} / {cell(t, bt)}"
            for lab in labels
            for r, nis, t in [cells[lab]]
        ]
        show_nd = n != prev_n
        prev_n = n
        prob_cell = problem_tex_name(prob) if row_in_block == 0 else ""
        n_cell = fmt_n_dx(n, dim) if show_nd else ""
        d_cell = fmt_n(dim) if show_nd else ""
        row_in_block += 1
        lines.append(
            f"{prob_cell} & {n_cell} & {d_cell} & {fmt_noise(noise)} & "
            + " & ".join(bits)
            + r" \\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\endgroup",
        r"\par\smallskip",
        r"\begin{minipage}{\textwidth}",
        r"\footnotesize\raggedright",
        notes,
        r"\end{minipage}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines), len(keys)


MULTI_ORDER = [
    ("buckling", 4),
    ("borehole", 8),
    ("wing", 10),
    ("ackley", 20),
    ("griewank", 20),
    ("zakharov", 20),
    ("ackley", 40),
    ("dixon_price", 40),
]
def table_tex_multi(rows, arms, caption, label, notes, agg):
    """Problem order and $N$/$D_x$ layout match the benchmark table."""
    labels = [lab for lab, _ in arms]
    id_of = {lab: cfg for lab, cfg in arms}
    g = defaultdict(lambda: defaultdict(list))
    for prob, dim, n, noise, cfg, r, nis, t in rows:
        if cfg not in id_of.values():
            continue
        if prob == "rosenbrock":
            continue
        if noise is not None and float(noise) == 0.0:
            continue
        g[(prob, dim, n, noise)][cfg].append((r, nis, t))

    blocks = defaultdict(list)
    for prob, dim, n, noise in g:
        blocks[(prob, dim)].append((n, noise))

    order_index = {key: i for i, key in enumerate(MULTI_ORDER)}
    block_keys = [k for k in MULTI_ORDER if k in blocks]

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
        r"\begin{tabular}{@{}lccc" + "c" * len(arms) + r"@{}}",
        r"\toprule",
        "Problem & $N$ & $D_x$ & Noise & " + " & ".join(labels) + r" \\",
        r"\midrule",
    ]
    n_rows = 0
    for bi, (prob, dim) in enumerate(block_keys):
        if bi:
            lines.append(r"\midrule")
        settings = sorted(
            blocks[(prob, dim)],
            key=lambda s: (
                (float(s[0]) / float(dim)) if s[0] is not None and dim else 0,
                s[1] if s[1] is not None else 0,
            ),
        )
        prev_n = object()
        for si, (n, noise) in enumerate(settings):
            items_by = g[(prob, dim, n, noise)]
            cells = {}
            for lab, cfg in arms:
                items = items_by[cfg]
                cells[lab] = (
                    agg(_clean([i[0] for i in items])),
                    agg(_clean([i[1] for i in items])),
                    agg(_clean([i[2] for i in items])),
                )

            def best(metric, cells=cells):
                vals = [cells[a][metric] for a in labels if cells[a][metric] is not None]
                return min(vals) if vals else None

            br, bn, bt = best(0), best(1), best(2)

            def cell(v, best_v):
                s = fmt(v)
                if best_v is not None and v is not None and s == fmt(best_v):
                    return r"\textbf{" + s + "}"
                return s

            bits = [
                f"{cell(r, br)} / {cell(nis, bn)} / {cell(t, bt)}"
                for lab in labels
                for r, nis, t in [cells[lab]]
            ]
            show_nd = n != prev_n
            prev_n = n
            prob_cell = problem_tex_name(prob) if si == 0 else ""
            n_cell = fmt_n_dx(n, dim) if show_nd else ""
            d_cell = fmt_n(dim) if show_nd else ""
            lines.append(
                f"{prob_cell} & {n_cell} & {d_cell} & {fmt_noise(noise)} & "
                + " & ".join(bits)
                + r" \\"
            )
            n_rows += 1
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\endgroup",
        r"\par\smallskip",
        r"\begin{minipage}{\textwidth}",
        r"\footnotesize\raggedright",
        notes,
        r"\end{minipage}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines), n_rows


def _agg_word(aggregate):
    return "medians" if aggregate == "median" else "means"


def _slash_caption(kind: str, aggregate: str, extra: str = "") -> str:
    center = "median" if aggregate == "median" else "mean"
    base = (
        rf"{kind}. Each cell: RRMSE / NIS / $t$ ({center} over 10 seeds). "
        r"Lower is better. Bold = best within metric on the row (all ties)."
    )
    return base + extra


def main():
    p = argparse.ArgumentParser(description="RRMSE/NIS/time ablation tables from fullbench JSON.")
    p.add_argument("--aggregate", choices=("median", "mean"), default="median")
    p.add_argument(
        "--docs",
        type=Path,
        default=None,
        help="Output folder (default: docs / docs2; use docs3 for Overleaf names).",
    )
    p.add_argument("--oned", type=Path, default=ONED)
    p.add_argument("--mult", type=Path, default=MULT)
    args = p.parse_args()
    args.docs = resolve_docs_arg(args.docs, args.aggregate, docs=DOCS, docs2=DOCS2)
    agg = aggregate_fn(args.aggregate)
    word = _agg_word(args.aggregate)

    args.docs.mkdir(parents=True, exist_ok=True)

    oned_tex, n1 = table_tex(
        load(args.oned),
        ARMS_1D,
        caption=_slash_caption(r"1D full-arm ablation ($N{=}20$)", args.aggregate),
        label="tab:ablation-onedim-full",
        notes=(
            r"\textbf{Notes:} G0: ExactGP softplus defaults; S: SoftClamp alone;" "\n"
            r"I: Sobol inits alone; L: Log-scale parameterization alone; LS: L + S;" "\n"
            r"LI: L + I; P: full GP+."
        ),
        agg=agg,
    )
    mult_tex, n2 = table_tex_multi(
        load(args.mult),
        ARMS_MD,
        caption=_slash_caption(
            r"Multi-D additive ablation",
            args.aggregate,
            r" Ackley and Dixon--Price at $D_x{=}40$ use $N\in\{200,800\}$.",
        ),
        label="tab:ablation-multid",
        notes=(
            r"\textbf{Notes:} G0: GPyTorch-style defaults; "
            r"L: G0 + $\log_{10}$; LS: L + SoftClamp; P: full GP+."
        ),
        agg=agg,
    )

    out_1d = args.docs / median_ablation_filename(args.docs, "1d", args.aggregate)
    out_md = args.docs / median_ablation_filename(args.docs, "md", args.aggregate)
    out_1d.write_text(oned_tex, encoding="utf-8")
    out_md.write_text(mult_tex, encoding="utf-8")
    print(f"aggregate={args.aggregate} ({word})")
    print(f"Wrote {out_1d} ({n1} rows)")
    print(f"Wrote {out_md} ({n2} rows)")


if __name__ == "__main__":
    main()
