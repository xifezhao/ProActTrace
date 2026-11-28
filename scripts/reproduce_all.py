"""Master One-Command Reproduction Pipeline for ProActTrace (IEEE/ACM Results Reproduced).

Executes all benchmark experiments, empirical audits, statistical tests, and
exports machine-readable JSON + LaTeX/PGFPlots data files to `results/`.

Usage:
    python3 scripts/reproduce_all.py --mode kick-the-tires
    python3 scripts/reproduce_all.py --mode full
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from experiments.run_benchmark import run_main_benchmark
from experiments.run_privacy_audit import run_privacy_audit
from experiments.run_rq1_staleness import run_rq1_staleness
from experiments.run_rq2_frontier import run_rq2_frontier
from experiments.run_rq3_leakage import run_rq3_leakage
from experiments.run_rq4_judge_audit import run_rq4_judge_audit
from experiments.run_sensitivity import run_sensitivity_and_stat_tests
from scripts.export_latex_tables import export_all_latex_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all ProActTrace tables and figures.")
    parser.add_argument(
        "--mode",
        choices=["kick-the-tires", "full"],
        default="kick-the-tires",
        help="'kick-the-tires' (~5s smoke run) or 'full' (complete multi-seed reproduction).",
    )
    parser.add_argument("--output-dir", type=str, default=str(ROOT / "results"))
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "kick-the-tires":
        n_traces, n_trials, n_seeds, n_boot = 20, 6, 2, 500
    else:
        n_traces, n_trials, n_seeds, n_boot = 48, 16, 3, 2000

    t0 = time.time()
    print(f"=== ProActTrace Reproduction Pipeline (mode={args.mode}) ===")

    steps = [
        ("privacy_audit.json", lambda: run_privacy_audit(num_traces=n_traces, num_trials=n_trials, boot_resamples=n_boot)),
        ("main_benchmark.json", lambda: run_main_benchmark(num_traces=n_traces, num_seeds=n_seeds)),
        ("rq1_staleness.json", lambda: run_rq1_staleness(num_traces=n_traces, boot_resamples=n_boot)),
        ("rq2_frontier.json", lambda: run_rq2_frontier(num_traces=n_traces, boot_resamples=n_boot)),
        ("rq3_leakage.json", lambda: run_rq3_leakage(num_traces=n_traces, boot_resamples=n_boot)),
        ("rq4_judge_audit.json", lambda: run_rq4_judge_audit(num_trajectories=n_traces)),
        ("sensitivity_and_stats.json", lambda: run_sensitivity_and_stat_tests(num_traces=n_traces, boot_resamples=n_boot)),
    ]

    for fname, fn in steps:
        ts = time.time()
        result = fn()
        target = out_dir / fname
        target.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"  [OK] {fname:30s} ({time.time() - ts:.2f}s)")

    export_all_latex_artifacts(out_dir)
    print(f"=== Completed in {time.time() - t0:.2f}s. Artifacts in {out_dir} ===")


if __name__ == "__main__":
    main()
