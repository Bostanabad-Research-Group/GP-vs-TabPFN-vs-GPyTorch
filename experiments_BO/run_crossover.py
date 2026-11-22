"""Run EI 2x2 AF crossover cells and optional G0/T0 redos.

Order (default):
  1) NEW: G1 (GP + 5k Sobol), T1 (PFN + continuous EI)
  2) REDO: G0 (GP + continuous EI), T0 (PFN + 5k Sobol)

Results under results/bo_results/bo_new_results/crossover/<CELL>/...

Examples:
  python run_crossover.py --cells G1 T1 --problems wing --num-runs 1 --noise 0.08
  python run_crossover.py --cells G1 T1 G0 T0 --num-runs 10 --noise 0.08
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

from result_paths import new_results  # noqa: E402

RESULTS = new_results("bo") / "crossover"

CELLS = {
    # Flags mirror run_jmd_crossover.py. For PFN cells only pfn_optimize_af selects AF mode.
    "G0": {"run_models": "gp", "gp_optimize_af": True, "pfn_optimize_af": False, "folder": "G0_gp_continuous"},
    "G1": {"run_models": "gp", "gp_optimize_af": False, "pfn_optimize_af": False, "folder": "G1_gp_sobol5k"},
    "T0": {"run_models": "pfn", "gp_optimize_af": False, "pfn_optimize_af": False, "folder": "T0_pfn_sobol5k"},
    "T1": {"run_models": "pfn", "gp_optimize_af": False, "pfn_optimize_af": True, "folder": "T1_pfn_continuous"},
}


def _cases():
    from B1_wing_SF_GPvsPFN import wing_SF_GPvsPFN_BO
    from B2_buckling_SF_GPvsPFN import buckling_SF_GPvsPFN_BO
    from B3_borehole_SF_GPvsPFN import borehole_SF_GPvsPFN_BO
    from B4_ackley_GPvsPFN import ackley_GPvsPFN_BO
    from B7_zakharov_GPvsPFN import zakharov_GPvsPFN_BO
    from B8_griewank_GPvsPFN import griewank_GPvsPFN_BO
    from B9_dixon_price_GPvsPFN import dixon_price_GPvsPFN_BO

    return [
        ("wing", None, "B1_wing", wing_SF_GPvsPFN_BO),
        ("buckling", None, "B2_buckling", buckling_SF_GPvsPFN_BO),
        ("borehole", None, "B3_borehole", borehole_SF_GPvsPFN_BO),
        ("ackley", 20, "B4_ackley", ackley_GPvsPFN_BO),
        ("griewank", 20, "B8_griewank", griewank_GPvsPFN_BO),
        ("zakharov", 20, "B7_zakharov", zakharov_GPvsPFN_BO),
        ("ackley", 40, "B4_ackley", ackley_GPvsPFN_BO),
        ("dixon_price", 40, "B9_dixon_price", dixon_price_GPvsPFN_BO),
    ]


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BO AF crossover runner")
    p.add_argument("--cells", nargs="+", default=["G1", "T1"], choices=list(CELLS))
    p.add_argument("--problems", nargs="*", default=None)
    p.add_argument("--noise", nargs="*", type=float, default=[0.08])
    p.add_argument("--num-runs", type=int, default=10)
    p.add_argument("--pfn-version", default="v2.5")
    return p.parse_args()


def main() -> None:
    args = _parse()
    import os
    import warnings

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    warnings.filterwarnings("ignore", message=".*Deterministic behavior was enabled.*")
    warnings.filterwarnings("ignore", message=".*cumsum_cuda_kernel does not have a deterministic.*")

    import run_BO
    import defaults

    defaults.TRAINER_INFO = False
    defaults.PLOT_METRICS = False
    run_BO.PFN_VERSION = args.pfn_version

    cases = _cases()
    if args.problems:
        wanted = {x.lower() for x in args.problems}
        cases = [c for c in cases if c[0] in wanted]

    RESULTS.mkdir(parents=True, exist_ok=True)
    manifest = []
    for cell in args.cells:
        cfg = CELLS[cell]
        for problem, dims, sub, fn in cases:
            for noise in args.noise:
                save = RESULTS / cfg["folder"] / sub
                save.mkdir(parents=True, exist_ok=True)
                label = f"{cell} {problem} dims={dims} noise={noise} x{args.num_runs}"
                print("\n" + "=" * 70)
                print("START", label)
                print("=" * 70, flush=True)
                kwargs = dict(
                    num_runs=args.num_runs,
                    start_size=5,
                    noise_train=float(noise),
                    noise_test=float(noise),
                    save_path=str(save),
                    run_models=cfg["run_models"],
                    gp_optimize_af=cfg["gp_optimize_af"],
                    pfn_optimize_af=cfg["pfn_optimize_af"],
                    n_AF_opt=defaults.BO_N_AF_OPT,
                    n_AF_sample=defaults.BO_N_AF_SAMPLE,
                    max_iter=defaults.BO_MAX_ITER,
                    patience_no_improve=defaults.BO_PATIENCE_NO_IMPROVE,
                    acquisition="EI",
                )
                if dims is not None:
                    kwargs["dimensions"] = int(dims)
                if cfg["run_models"] == "pfn":
                    kwargs["num_inits"] = 0
                entry = {"label": label, "cell": cell, "problem": problem, "dims": dims, "noise": noise, "save": str(save)}
                try:
                    fn(**kwargs)
                    entry["ok"] = True
                except Exception:
                    entry["ok"] = False
                    entry["error"] = traceback.format_exc()
                    print(entry["error"], flush=True)
                manifest.append(entry)
                (RESULTS / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                print("DONE" if entry["ok"] else "FAIL", label, flush=True)

    print("\nWrote", RESULTS / "manifest.json")


if __name__ == "__main__":
    main()
