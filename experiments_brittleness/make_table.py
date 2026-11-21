"""Aggregate per-cell JSON → CSV (+ optional LaTeX sketch) for Table T-Brittle.

Primary columns: G0, L, LS, LSI, P (add-from-GPyTorch ladder).
Legacy A–E still aggregated if present in a results dir.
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
from configs import PRIMARY_IDS


def _load_cells(results_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(results_dir.glob("*.json")):
        if path.name.startswith("_") or path.name.startswith("t_"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        cell = data.get("cell") or {}
        summary = data.get("summary") or {}
        status = data.get("status")
        rows.append(
            {
                "problem": cell.get("problem"),
                "dimensions": cell.get("dimensions"),
                "train_size": cell.get("train_size"),
                "n_train": cell.get("n_train"),
                "noise": cell.get("noise"),
                "seed_index": cell.get("seed_index"),
                "config_id": cell.get("config_id"),
                "status": status,
                "pct_fail": summary.get("pct_fail") if status == "ok" else 100.0,
                "nugget_iqr": summary.get("nugget_iqr") if status == "ok" else None,
                "rrmse_best": (
                    summary.get("rrmse_best") or summary.get("selected_rrmse")
                    if status == "ok"
                    else None
                ),
                "rrmse_median_nll": summary.get("rrmse_median_nll") if status == "ok" else None,
                "nis_best": summary.get("nis_best") or summary.get("selected_nis"),
                "wall_s": summary.get("wall_s"),
                "error": data.get("error"),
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

    cells: dict[tuple, dict] = defaultdict(dict)
    for (prob, dim, ts, noise, cfg), items in groups.items():
        cells[(prob, dim, ts, noise)][cfg] = {
            "pct_fail": _mean([i["pct_fail"] for i in items]),
            "nugget_iqr": _mean([i["nugget_iqr"] for i in items]),
            "rrmse_best": _mean([i["rrmse_best"] for i in items]),
            "rrmse_median_nll": _mean([i["rrmse_median_nll"] for i in items]),
            "n_seeds": len(items),
            "n_error": sum(1 for i in items if i.get("status") == "error"),
        }

    # Detect which config IDs appeared
    all_cfgs: set[str] = set()
    for cfg_map in cells.values():
        all_cfgs.update(cfg_map.keys())
    # Prefer primary ladder order, then legacy, then anything else
    preferred = list(PRIMARY_IDS) + ["G1", "F", "A", "B", "C", "D", "E"]
    cfg_order = [c for c in preferred if c in all_cfgs] + sorted(
        c for c in all_cfgs if c not in preferred
    )

    out = []
    for (prob, dim, ts, noise), cfg_map in sorted(cells.items()):
        row = {
            "problem": prob,
            "dimensions": dim,
            "train_size": ts,
            "noise": noise,
        }
        for cfg in cfg_order:
            block = cfg_map.get(cfg)
            if not block:
                row[f"{cfg}_pct_fail"] = None
                row[f"{cfg}_nugget_iqr"] = None
                row[f"{cfg}_rrmse_best"] = None
                continue
            row[f"{cfg}_pct_fail"] = block["pct_fail"]
            row[f"{cfg}_nugget_iqr"] = block["nugget_iqr"]
            row[f"{cfg}_rrmse_best"] = block["rrmse_best"]
            if cfg in ("G0", "A"):
                row[f"{cfg}_best_vs_median_rrmse"] = (
                    None
                    if block["rrmse_best"] is None or block["rrmse_median_nll"] is None
                    else f"{block['rrmse_best']:.4g} / {block['rrmse_median_nll']:.4g}"
                )
        row["lever_adds_G0_to_ok"] = _guess_lever_add(cfg_map)
        out.append(row)
    return out


def _guess_lever_add(cfg_map: dict) -> str:
    """Which *added* lever first recovers P-like success from G0 (quality + fail)."""

    def fail_rate(cfg: str) -> float | None:
        b = cfg_map.get(cfg)
        if not b or b.get("pct_fail") is None:
            return None
        return float(b["pct_fail"])

    def rrmse(cfg: str) -> float | None:
        b = cfg_map.get(cfg)
        if not b or b.get("rrmse_best") is None:
            return None
        return float(b["rrmse_best"])

    def ok(cfg: str) -> bool:
        """Success: low opt-fail and RRMSE within 10% of P (or LSI) when available."""
        fr = fail_rate(cfg)
        if fr is not None and fr >= 25.0:
            return False
        ref = rrmse("P") if rrmse("P") is not None else rrmse("LSI")
        rr = rrmse(cfg)
        if ref is not None and rr is not None and ref > 0 and rr > 1.1 * ref:
            return False
        if fr is None and rr is None:
            return False
        return True

    if not ok("P") and not ok("LSI"):
        return "none"
    # Smallest prefix of the add ladder that matches P/LSI
    if ok("G0"):
        return "G0 already ok"
    if ok("L"):
        return "+log"
    if ok("LS"):
        return "+SoftClamp"
    if ok("LSI"):
        return "+GP+ inits"
    if ok("P"):
        return "full GP+ only"
    return "mixed"


def to_latex_sketch(rows: list[dict]) -> str:
    cols = ["G0", "L", "LS", "LSI", "P"]
    lines = [
        r"% Auto sketch — add-from-GPyTorch ladder; polish before paper",
        r"\begin{tabular}{lll" + "c" * len(cols) + "ll}",
        r"\toprule",
        r"Problem & $N$ & $\sigma$ & "
        + " & ".join(cols)
        + r" & Lever add & G0 best/med RRMSE \\",
        r"\midrule",
    ]
    for r in rows:
        n = int(r["train_size"]) * int(r["dimensions"])

        def cell(cfg):
            pf = r.get(f"{cfg}_pct_fail")
            nq = r.get(f"{cfg}_nugget_iqr")
            rr = r.get(f"{cfg}_rrmse_best")
            if pf is None and rr is None:
                return "—"
            pf_s = "—" if pf is None else f"{pf:.0f}"
            nq_s = "—" if nq is None else f"{nq:.2g}"
            rr_s = "—" if rr is None else f"{rr:.3g}"
            return f"{pf_s}/{nq_s}/{rr_s}"

        g0_bm = r.get("G0_best_vs_median_rrmse") or r.get("A_best_vs_median_rrmse") or ""
        lines.append(
            f"{r['problem']} & {n} & {r['noise']} & "
            + " & ".join(cell(c) for c in cols)
            + f" & {r.get('lever_adds_G0_to_ok','')} & {g0_bm} \\\\"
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
        print(f"No cell JSONs in {args.results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
