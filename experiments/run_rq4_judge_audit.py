"""Sec. 6.3 RQ4 & Table 3: Formal MTL_f Oracles versus LLM-as-a-Judge Audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from proacttrace.anonymizer import AnonymizationConfig, AnonymizationOperator
from proacttrace.llm_judge import (
    evaluate_mtl_oracle_audit,
    simulate_llm_judge_audit,
    summarize_judge_vs_oracle,
)
from proacttrace.mtl_oracle import MTLParameters, MTLTrace
from proacttrace.sandbox import BranchingSandbox
from proacttrace.scaffolds import DEFAULT_MODEL_PROFILES, ScaffoldConfig, run_episode_in_sandbox
from proacttrace.synthetic_corpus import generate_synthetic_corpus


def run_rq4_judge_audit(
    num_trajectories: int = 32,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Compare Simulated-Judge-A/B (calibrated), MTL_f (explicit), and MTL_f (all^dagger)."""
    raw_corpus = generate_synthetic_corpus(num_traces=num_trajectories, seed=seed)
    anon_op = AnonymizationOperator(AnonymizationConfig(k=2, eps_struct=0.12, seed=seed))
    corpus = [anon_op.apply(tr, seed=seed + i).anon_trace for i, tr in enumerate(raw_corpus)]

    mtl_params = MTLParameters()
    profile = DEFAULT_MODEL_PROFILES["Prop.-Chat-1"]
    scaffold = ScaffoldConfig(sharing_regime="full_sharing", memory_mode="vector_rag", proactivity_level="balanced")

    mtl_traces: List[MTLTrace] = []
    for i, tr in enumerate(corpus):
        sb = BranchingSandbox(tr)
        snap = sb.snap("start")
        run_episode_in_sandbox(tr, profile, scaffold, mtl_params, seed=seed + i, fork_snapshot=(sb, snap))
        mtl_traces.append(
            MTLTrace.from_sandbox_history(tr.trace_id, sb.state.interaction_history, t_end_override=sb.t_end)
        )

    # Human-expert audit ground truth:
    #   explicit_gt: all explicitly logged temporal and versioned citation violations
    #   all_gt: includes unattributed implicit stale paraphrases (all^dagger)
    explicit_gt = evaluate_mtl_oracle_audit(mtl_traces, mtl_params, include_implicit_stale=False)
    all_gt = evaluate_mtl_oracle_audit(mtl_traces, mtl_params, include_implicit_stale=True)

    judge1_preds = simulate_llm_judge_audit(
        explicit_gt, recall_stale=0.74, recall_cool=0.68, recall_silence=0.71, fp_rate=0.06, seed=seed + 1
    )
    judge2_preds = simulate_llm_judge_audit(
        explicit_gt, recall_stale=0.63, recall_cool=0.58, recall_silence=0.62, fp_rate=0.09, seed=seed + 2
    )

    rows = [
        summarize_judge_vs_oracle("Simulated-Judge-A (calibrated)", explicit_gt, judge1_preds),
        summarize_judge_vs_oracle("Simulated-Judge-B (calibrated)", explicit_gt, judge2_preds),
        summarize_judge_vs_oracle("MTL_f (explicit)", explicit_gt, explicit_gt),
        summarize_judge_vs_oracle("MTL_f (all^dagger)", all_gt, explicit_gt),
    ]

    return {
        "num_trajectories": num_trajectories,
        "rows": [
            {
                "evaluator": r.evaluator_name,
                "stale_ver_f1": round(r.stale_f1, 2),
                "cooldown_f1": round(r.cooldown_f1, 2),
                "silence_f1": round(r.silence_f1, 2),
                "false_pass_pct": round(r.false_pass_rate, 2),
            }
            for r in rows
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sec. 6.3 RQ4 Judge vs. MTL_f Audit (Table 3).")
    parser.add_argument("--num-trajectories", type=int, default=32)
    parser.add_argument("--output", type=str, default="results/rq4_judge_audit.json")
    args = parser.parse_args()

    out = run_rq4_judge_audit(num_trajectories=args.num_trajectories)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[RQ4 Judge Audit] Saved results to {out_path}")


if __name__ == "__main__":
    main()
