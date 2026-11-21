#!/usr/bin/env python3
"""Aggregate per-cell JSON → CSV (+ optional LaTeX sketch) for Table T-Brittle.

TODO (when results exist):
- Merge quality-fail (%bad) separately from opt-fail (%fail) for appendix.
- Fill lever_flips column with design §2 rule + human inspection (heuristic only).
- Optional: read ``restarts.jsonl`` for NLL–RRMSE scatter / lengthscale IQR appendix.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import defaults


def _load_cells(results_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(results_dir.glob("*.json")):
        if path.name.startswith("_"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if data.get("status") != "ok":
            continue
        cell = data.get("cell") or {}
        summary = data.get("summary") or {}
        rows.append(
            {
                "problem": cell.get("problem"),
                "dimensions": cell.get("dimensions"),
                "train_size": cell.get("train_size"),
                "n_train": cell.get("n_train"),
                "noise": cell.get("noise"),
                "seed_index": cell.get("seed_index"),
                "config_id": cell.get("config_id"),
                "pct_fail": summary.get("pct_fail"),
                "nugget_iqr": summary.get("nugget_iqr"),
                "rrmse_best": summary.get("rrmse_best") or summary.get("selected_rrmse"),
                "rrmse_median_nll": summary.get("rrmse_median_nll"),
                "nis_best": summary.get("nis_best") or summary.get("selected_nis"),
                "wall_s": summary.get("wall_s"),
                "path": str(path),
            }
        )
    return rows


def _mean(vals: list[float | None]) -> float | None:
    xs = [float(v) for v in vals if v is not None]
    if not xs:
        return None
    return sum(xs) / len(xs)


def aggregate_for_table(rows: list[dict]) -> list[dict]:
    """One row per problem×N×noise; columns per config (mean over seeds)."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        key = (r["problem"], r["dimensions"], r["train_size"], r["noise"], r["config_id"])
        groups[key].append(r)

    # pivot
    cells: dict[tuple, dict] = defaultdict(dict)
    for (prob, dim, ts, noise, cfg), items in groups.items():
        cells[(prob, dim, ts, noise)][cfg] = {
            "pct_fail": _mean([i["pct_fail"] for i in items]),
            "nugget_iqr": _mean([i["nugget_iqr"] for i in items]),
            "rrmse_best": _mean([i["rrmse_best"] for i in items]),
            "rrmse_median_nll": _mean([i["rrmse_median_nll"] for i in items]),
            "n_seeds": len(items),
        }

    out = []
    for (prob, dim, ts, noise), cfg_map in sorted(cells.items()):
        row = {
            "problem": prob,
            "dimensions": dim,
            "train_size": ts,
            "noise": noise,
        }
        for cfg in ("A", "B", "C", "D", "E", "F"):
            block = cfg_map.get(cfg)
            if not block:
                row[f"{cfg}_pct_fail"] = None
                row[f"{cfg}_nugget_iqr"] = None
                row[f"{cfg}_rrmse_best"] = None
                continue
            row[f"{cfg}_pct_fail"] = block["pct_fail"]
            row[f"{cfg}_nugget_iqr"] = block["nugget_iqr"]
            row[f"{cfg}_rrmse_best"] = block["rrmse_best"]
            if cfg == "A":
                row["A_best_vs_median_rrmse"] = (
                    None
                    if block["rrmse_best"] is None or block["rrmse_median_nll"] is None
                    else f"{block['rrmse_best']:.4g} / {block['rrmse_median_nll']:.4g}"
                )
        # Lever flip: heuristic placeholder — filled after human review / make_lever_column
        row["lever_flips_A_to_ok"] = _guess_lever(cfg_map)
        out.append(row)
    return out


def _guess_lever(cfg_map: dict) -> str:
    """Rough automatic guess; paper table should use the design §2 rule + inspection."""
    def ok(cfg: str) -> bool:
        b = cfg_map.get(cfg)
        if not b or b.get("pct_fail") is None:
            return False
        return b["pct_fail"] < 25.0

    if not ok("B"):
        return "none"
    # which single removal recreates failure relative to B
    needed = []
    if not ok("C"):
        needed.append("log")
    if not ok("D"):
        needed.append("SoftClamp")
    if not ok("E"):
        needed.append("multi-start")
    if not needed:
        return "B≈C≈D≈E"
    if len(needed) == 3:
        return "all needed"
    return "+".join(needed)


def to_latex_sketch(rows: list[dict]) -> str:
    lines = [
        r"% Auto sketch — polish before paper",
        r"\begin{tabular}{lll" + "c" * 5 + "ll}",
        r"\toprule",
        r"Problem & $N$ & $\sigma$ & A & B & C & D & E & Lever & A best/med RRMSE \\",
        r"\midrule",
    ]
    for r in rows:
        n = int(r["train_size"]) * int(r["dimensions"])
        def cell(cfg):
            pf = r.get(f"{cfg}_pct_fail")
            nq = r.get(f"{cfg}_nugget_iqr")
            rr = r.get(f"{cfg}_rrmse_best")
            if pf is None:
                return "—"
            return f"{pf:.0f}/{nq if nq is None else f'{nq:.2g}'}/{rr if rr is None else f'{rr:.3g}'}"

        lines.append(
            f"{r['problem']} & {n} & {r['noise']} & "
            + " & ".join(cell(c) for c in "ABCDE")
            + f" & {r.get('lever_flips_A_to_ok','')} & {r.get('A_best_vs_median_rrmse','')} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=Path, default=defaults.RESULTS_DIR)
    p.add_argument("--out-csv", type=Path, default=None)
    p.add_argument("--out-tex", type=Path, default=None)
    args = p.parse_args(argv)

    rows = _load_cells(args.results_dir)
    table = aggregate_for_table(rows)
    out_csv = args.out_csv or (args.results_dir / "t_brittle_summary.csv")
    out_tex = args.out_tex or (args.results_dir / "t_brittle_sketch.tex")
    args.results_dir.mkdir(parents=True, exist_ok=True)

    if table:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
            w.writeheader()
            w.writerows(table)
        out_tex.write_text(to_latex_sketch(table), encoding="utf-8")
        print(f"Wrote {out_csv} ({len(table)} rows) and {out_tex}")
    else:
        print(f"No successful cell JSONs in {args.results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
