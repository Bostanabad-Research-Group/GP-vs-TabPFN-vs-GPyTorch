"""JMD BO AF crossover suite driver (Kian entrypoint).

Env (run with this interpreter):
  C:\\Users\\kianb\\anaconda3\\envs\\GPvPFN_Nov_26\\python.exe

Cells (gp_optimize_af + pfn_optimize_af):
  G0  GP emu  + continuous AF   run_models=gp   gp_optimize_af=True   pfn_optimize_af=False
  G1  GP emu  + 5k Sobol        run_models=gp   gp_optimize_af=False  pfn_optimize_af=False
  T0  PFN emu + 5k Sobol        run_models=pfn  gp_optimize_af=False  pfn_optimize_af=False
  T1  PFN emu + continuous AF   run_models=pfn  gp_optimize_af=False  pfn_optimize_af=True
      (PFN continuous AF reuses GP multi-start L-BFGS EI entrypoint on the PFN surrogate)

Locked: n_AF_opt=16, num_runs=10, noise=0.08, acquisition=EI

Default order: T1, T0, G0  (G1 already done; pass --cells to override)
Results: results/bo_results/bo_new_results/crossover/<CELL>/...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

from result_paths import new_results  # noqa: E402

RESULTS = new_results("bo") / "crossover"

CELLS = {
    "G0": {
        "run_models": "gp",
        "gp_optimize_af": True,
        "pfn_optimize_af": False,
        "folder": "G0_gp_continuous",
        "desc": "GP emu + continuous AF",
    },
    "G1": {
        "run_models": "gp",
        "gp_optimize_af": False,
        "pfn_optimize_af": False,
        "folder": "G1_gp_sobol5k",
        "desc": "GP emu + 5k Sobol AF",
    },
    "T0": {
        "run_models": "pfn",
        "gp_optimize_af": False,
        "pfn_optimize_af": False,
        "folder": "T0_pfn_sobol5k",
        "desc": "PFN emu + 5k Sobol AF",
    },
    "T1": {
        "run_models": "pfn",
        "gp_optimize_af": False,
        "pfn_optimize_af": True,
        "folder": "T1_pfn_continuous",
        "desc": "PFN emu + continuous AF (pfn_optimize_af -> GP AF path on PFN)",
    },
}

# Per-cell problem skips (already have results / too slow).
# Wing + Borehole T1 x10 JSONs already on disk (pfn_optimize_af=True, n_AF_opt=16).
# Buckling always skipped for T1 (mixed-cat FD hang); kept in _cases for G0/G1.
SKIP_BY_CELL = {
    "T1": {"wing", "borehole", "buckling"},
}


def _cases():
    from B1_wing_SF_GPvsPFN import wing_SF_GPvsPFN_BO
    from B2_buckling_SF_GPvsPFN import buckling_SF_GPvsPFN_BO
    from B3_borehole_SF_GPvsPFN import borehole_SF_GPvsPFN_BO
    from B4_ackley_GPvsPFN import ackley_GPvsPFN_BO
    from B7_zakharov_GPvsPFN import zakharov_GPvsPFN_BO
    from B8_griewank_GPvsPFN import griewank_GPvsPFN_BO
    from B9_dixon_price_GPvsPFN import dixon_price_GPvsPFN_BO

    # Buckling is OK for GP continuous AF (G0) / Sobol (G1).
    # T1 always skips it: mixed cats × TabPFN FD continuous AF does not finish.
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
    p = argparse.ArgumentParser(description="JMD BO AF crossover suite")
    p.add_argument(
        "--cells",
        nargs="+",
        default=["T1", "T0", "G0"],  # G1 already done; G0 last for consistency check
        choices=list(CELLS),
    )
    p.add_argument("--problems", nargs="*", default=None)
    p.add_argument("--noise", type=float, default=0.08)
    p.add_argument("--num-runs", type=int, default=10)
    p.add_argument("--pfn-version", default="v2.5")
    p.add_argument(
        "--n-af-opt",
        type=int,
        default=16,
        help="Sobol multi-starts for continuous AF (locked 16 for paper; 64 for G0 ablations)",
    )
    p.add_argument(
        "--folder-override",
        default=None,
        help="If set, write all cells under crossover/<this> instead of the default cell folder "
        "(use a stamped name so G0-64 never overwrites G0-16 / G1).",
    )
    return p.parse_args()


def _print_flag_table() -> None:
    print("=" * 70)
    print("JMD crossover cell flags")
    print("=" * 70)
    print(
        f"{'cell':4s}  {'emu':3s}  {'gp_optimize_af':14s}  "
        f"{'pfn_optimize_af':15s}  AF mode"
    )
    for name, cfg in CELLS.items():
        if cfg["run_models"] == "gp":
            af = "continuous" if cfg["gp_optimize_af"] else "Sobol 5k"
        else:
            af = "continuous" if cfg["pfn_optimize_af"] else "Sobol 5k"
        print(
            f"{name:4s}  {cfg['run_models']:3s}  "
            f"{str(cfg['gp_optimize_af']):14s}  "
            f"{str(cfg['pfn_optimize_af']):15s}  {af}  | {cfg['desc']}"
        )
    print("locked: n_AF_opt=16  num_runs=10  noise=0.08  acquisition=EI")
    print("python:", sys.executable)
    print("=" * 70, flush=True)


def _cell_folder(cfg: dict, pfn_version: str) -> str:
    """Keep v2.5 at the legacy folder; put v2.0 beside it to avoid overwrite."""
    folder = cfg["folder"]
    if cfg["run_models"] != "pfn":
        return folder
    ver = str(pfn_version).lower()
    if ver in {"v2.0", "v2", "2.0"}:
        return f"{folder}_v2.0"
    return folder


def main() -> None:
    args = _parse()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    warnings.filterwarnings("ignore", message=".*Deterministic behavior was enabled.*")
    warnings.filterwarnings(
        "ignore", message=".*cumsum_cuda_kernel does not have a deterministic.*"
    )

    import defaults
    import run_BO

    defaults.TRAINER_INFO = False
    defaults.PLOT_METRICS = False
    defaults.BO_N_AF_OPT = int(args.n_af_opt)
    run_BO.PFN_VERSION = args.pfn_version

    _print_flag_table()
    print(f"pfn_version={args.pfn_version}  n_AF_opt={args.n_af_opt}", flush=True)
    if args.folder_override:
        print(f"folder_override={args.folder_override}", flush=True)

    cases = _cases()
    if args.problems:
        wanted = {x.lower() for x in args.problems}
        cases = [c for c in cases if c[0] in wanted]

    RESULTS.mkdir(parents=True, exist_ok=True)
    # v2.0 has no prior T1 JSONs; only skip completed wing/borehole for legacy v2.5.
    # Always skip T1 buckling (hang), even for v2.0.
    ver_l = str(args.pfn_version).lower()
    apply_skip = ver_l not in {"v2.0", "v2", "2.0"}
    manifest = []
    for cell in args.cells:
        cfg = CELLS[cell]
        skip = set(SKIP_BY_CELL.get(cell, set())) if apply_skip else set()
        if cell == "T1":
            skip.add("buckling")
        if args.folder_override:
            folder = str(args.folder_override)
        else:
            folder = _cell_folder(cfg, args.pfn_version)
        for problem, dims, sub, fn in cases:
            if problem in skip:
                print(
                    f"\nSKIP {cell} {problem} dims={dims}  "
                    f"(listed in SKIP_BY_CELL)",
                    flush=True,
                )
                continue
            save = RESULTS / folder / sub
            save.mkdir(parents=True, exist_ok=True)
            label = (
                f"{cell} {problem} dims={dims} noise={args.noise} "
                f"x{args.num_runs} pfn={args.pfn_version} n_AF_opt={args.n_af_opt}"
            )
            print("\n" + "=" * 70)
            print("START", label)
            print(
                f"  run_models={cfg['run_models']}  "
                f"gp_optimize_af={cfg['gp_optimize_af']}  "
                f"pfn_optimize_af={cfg['pfn_optimize_af']}  "
                f"n_AF_opt={args.n_af_opt}  folder={folder}",
                flush=True,
            )
            print("=" * 70, flush=True)
            kwargs = dict(
                num_runs=args.num_runs,
                start_size=5,
                noise_train=float(args.noise),
                noise_test=float(args.noise),
                save_path=str(save),
                run_models=cfg["run_models"],
                gp_optimize_af=cfg["gp_optimize_af"],
                pfn_optimize_af=cfg["pfn_optimize_af"],
                n_AF_opt=int(args.n_af_opt),
                n_AF_sample=defaults.BO_N_AF_SAMPLE,
                max_iter=defaults.BO_MAX_ITER,
                patience_no_improve=defaults.BO_PATIENCE_NO_IMPROVE,
                acquisition="EI",
            )
            if dims is not None:
                kwargs["dimensions"] = int(dims)
            if cfg["run_models"] == "pfn":
                kwargs["num_inits"] = 0
            entry = {
                "label": label,
                "cell": cell,
                "problem": problem,
                "dims": dims,
                "noise": args.noise,
                "pfn_version": args.pfn_version,
                "n_AF_opt": int(args.n_af_opt),
                "run_models": cfg["run_models"],
                "gp_optimize_af": cfg["gp_optimize_af"],
                "pfn_optimize_af": cfg["pfn_optimize_af"],
                "save": str(save),
            }
            try:
                fn(**kwargs)
                entry["ok"] = True
            except Exception:
                entry["ok"] = False
                entry["error"] = traceback.format_exc()
                print(entry["error"], flush=True)
            manifest.append(entry)
            man_name = f"manifest_jmd_T1_{args.pfn_version.replace('.', '')}.json"
            if args.cells != ["T1"]:
                man_name = (
                    f"manifest_jmd_{'-'.join(args.cells)}_"
                    f"{args.pfn_version.replace('.', '')}.json"
                )
            (RESULTS / man_name).write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )
            # Keep legacy path updated for tools that look there.
            (RESULTS / "manifest_jmd.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )
            print("DONE" if entry["ok"] else "FAIL", label, flush=True)

    print("\nWrote", RESULTS / "manifest_jmd.json")


if __name__ == "__main__":
    main()
