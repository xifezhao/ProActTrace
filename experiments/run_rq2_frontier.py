"""Sec. 6.3 RQ2 & Figure 3: Proactivity-Silence Pareto Frontier via Counterfactual Branching.

Forks Conservative, Balanced, and Aggressive prompt calibrations from identical
sandbox snapshots w_t via BranchingSandbox (M_sb) under Protocol II.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from proacttrace.anonymizer import AnonymizationConfig, AnonymizationOperator
from proacttrace.mtl_oracle import MTLParameters
from proacttrace.protocols import split_protocol_ii_disjoint
from proacttrace.sandbox import BranchingSandbox
from proacttrace.scaffolds import DEFAULT_MODEL_PROFILES, ScaffoldConfig, run_episode_in_sandbox
from proacttrace.stats import bootstrap_ci
from proacttrace.synthetic_corpus import generate_synthetic_corpus

LEVELS = ("conservative", "balanced", "aggressive")


def run_rq2_frontier(
    num_traces: int = 40,
    boot_resamples: int = 5000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Trace Effective Need Coverage vs. Disturbance Rate across models and calibrations."""
    raw_corpus = generate_synthetic_corpus(num_traces=num_traces, seed=seed)
    anon_op = AnonymizationOperator(AnonymizationConfig(k=2, eps_struct=0.12, seed=seed))
    corpus = [anon_op.apply(tr, seed=seed + i).anon_trace for i, tr in enumerate(raw_corpus)]
    test_traces = split_protocol_ii_disjoint(corpus, seed=seed).test_scored
    mtl_params = MTLParameters()

    curves: Dict[str, List[Dict[str, Any]]] = {}

    for model_name, profile in DEFAULT_MODEL_PROFILES.items():
        pts: List[Dict[str, Any]] = []
        for level in LEVELS:
            sc = ScaffoldConfig(
                sharing_regime="full_sharing",
                memory_mode="vector_rag",
                proactivity_level=level,
            )
            dist_vals: List[float] = []
            cov_vals: List[float] = []
            dismiss_viols: List[float] = []
            cool_viols: List[float] = []
            for tr in test_traces:
                # Create snapshot w_t at initial state and fork deterministically
                sb = BranchingSandbox(tr)
                snap = sb.snap("w0_fork")
                ep = run_episode_in_sandbox(
                    tr,
                    profile,
                    sc,
                    mtl_params,
                    seed=seed,
                    fork_snapshot=(sb, snap),
                )
                dist_vals.append(100.0 * ep.disturbance_rate)
                cov_vals.append(100.0 * ep.effective_coverage)
                dismiss_viols.append(100.0 * ep.dismissal_violation_rate)
                cool_viols.append(100.0 * ep.cooldown_violation_rate)

            d_ci = bootstrap_ci(dist_vals, num_resamples=boot_resamples, seed=seed)
            c_ci = bootstrap_ci(cov_vals, num_resamples=boot_resamples, seed=seed)
            pts.append(
                {
                    "level": level,
                    "dist": round(d_ci.mean, 2),
                    "cov": round(c_ci.mean, 2),
                    "dist_ci": round(d_ci.half_width, 2),
                    "cov_ci": round(c_ci.half_width, 2),
                    "dismiss_viol_pct": round(sum(dismiss_viols) / max(len(dismiss_viols), 1), 2),
                    "cool_viol_pct": round(sum(cool_viols) / max(len(cool_viols), 1), 2),
                }
            )
        curves[model_name] = pts

    return {"protocol": "Protocol_II_Disjoint", "curves": curves}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sec. 6.3 RQ2 Frontier (Figure 3).")
    parser.add_argument("--num-traces", type=int, default=40)
    parser.add_argument("--output", type=str, default="results/rq2_frontier.json")
    args = parser.parse_args()

    out = run_rq2_frontier(num_traces=args.num_traces)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[RQ2 Frontier] Saved results to {out_path}")


if __name__ == "__main__":
    main()
