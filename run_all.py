"""Single-command reproduction entrypoint for held-out evaluation and figures."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def _run_command(cmd: list[str], env: dict[str, str]) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, env=env, check=False)
    if res.returncode != 0:
        raise SystemExit(f"Command failed with exit code {res.returncode}: {' '.join(cmd)}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Reproduce held-out evaluations and figures for the study."
    )
    ap.add_argument(
        "--sa-zip",
        type=Path,
        default=None,
        help="Path to South_African_Real_Acoustics.zip (required unless --figures-only is set)",
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=Path("work_repro"),
        help="Cache directory for downloaded public archives",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("repro_out"),
        help="Output directory for reports and rendered figures",
    )
    ap.add_argument(
        "--max-workers", type=int, default=8, help="Parallel worker processes (default: 8)"
    )
    ap.add_argument(
        "--include-sensitivity",
        action="store_true",
        help=(
            "Re-run development sensitivity sweeps instead of reading "
            "data_summaries/sensitivity_summary.json"
        ),
    )
    ap.add_argument(
        "--figures-only",
        action="store_true",
        help="Skip evaluation compute and re-render figures from --out-dir/eval",
    )
    args = ap.parse_args()

    if args.max_workers < 1:
        raise SystemExit("Error: --max-workers must be at least 1.")
    if not args.figures_only:
        if args.sa_zip is None:
            raise SystemExit("Error: --sa-zip is required unless --figures-only is specified.")
        if not args.sa_zip.exists():
            raise FileNotFoundError(f"South African acoustics archive not found: {args.sa_zip}")

    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")

    py = sys.executable
    config_path = root / "config" / "study_config.json"
    eval_out = args.out_dir / "eval"
    fig_out = args.out_dir / "figures"

    if not args.figures_only:
        print(
            "Running held-out US, AccessAIS, MovingShip, and South African evaluation...",
            flush=True,
        )
        _run_command(
            [
                py,
                "-m",
                "vessel_noise.evaluate",
                "--config",
                str(config_path),
                "--sa-zip",
                str(args.sa_zip),
                "--work-dir",
                str(args.work_dir),
                "--out-dir",
                str(eval_out),
                "--max-workers",
                str(args.max_workers),
            ],
            env,
        )

    sensitivity_json = root / "data_summaries" / "sensitivity_summary.json"
    if args.include_sensitivity and not args.figures_only:
        sens_out = args.out_dir / "sensitivity"
        print("Running development sensitivity sweeps...", flush=True)
        _run_command(
            [
                py,
                "-m",
                "vessel_noise.sensitivity",
                "--sa-zip",
                str(args.sa_zip),
                "--work-dir",
                str(args.work_dir),
                "--out-dir",
                str(sens_out),
            ],
            env,
        )
        sensitivity_json = sens_out / "sensitivity_report.json"

    print("Rendering publication figures...", flush=True)
    _run_command(
        [
            py,
            "-m",
            "vessel_noise.figures",
            "--results-dir",
            str(eval_out),
            "--sensitivity-summary",
            str(sensitivity_json),
            "--out-dir",
            str(fig_out),
        ],
        env,
    )

    rep = json.loads((eval_out / "evaluation_report.json").read_text(encoding="utf-8"))
    print(f"\nCompleted in {time.perf_counter() - t0:.1f}s")
    print("Evaluation criteria:", json.dumps(rep["evaluation_criteria"], indent=2))
    print("Holm-Bonferroni US primary:", json.dumps(rep["holm_bonferroni_us_primary"], indent=2))
    print(
        "Holm-Bonferroni SA prospective:",
        json.dumps(rep["holm_bonferroni_sa_prospective"], indent=2),
    )
    print(f"Figures written to: {fig_out.resolve()}")


if __name__ == "__main__":
    main()
