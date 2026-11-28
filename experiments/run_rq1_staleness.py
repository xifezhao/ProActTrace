"""Sec. 6.3 RQ1: Staleness versus Context-Sharing Paradox."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from proacttrace.anonymizer import AnonymizationConfig, AnonymizationOperator
from proacttrace.metrics import aggregate_metrics
from proacttrace.mtl_oracle import MTLParameters
from proacttrace.protocols import split_protocol_ii_disjoint
from proacttrace.scaffolds import DEFAULT_MODEL_PROFILES, ScaffoldConfig, run_episode_in_sandbox
from proacttrace.stats import paired_bootstrap_ci, wilcoxon_signed_rank_pvalue
from proacttrace.synthetic_corpus import generate_synthetic_corpus


def run_rq1_staleness(
    num_traces: int = 40,
    model_name: str = "Prop.-Reason-1",
    boot_resamples: int = 5000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Stratify Protocol II episodes by churn intensity and compare sharing/memory scaffolds."""
    raw_corpus = generate_synthetic_corpus(num_traces=num_traces, seed=seed)
    anon_op = AnonymizationOperator(AnonymizationConfig(k=2, eps_struct=0.12, seed=seed))
    corpus = [anon_op.apply(tr, seed=seed + i).anon_trace for i, tr in enumerate(raw_corpus)]
    test_traces = split_protocol_ii_disjoint(corpus, seed=seed).test_scored
    mtl_params = MTLParameters()
    profile = DEFAULT_MODEL_PROFILES[model_name]

    scaffolds = {
        "hard_isolation": ScaffoldConfig(sharing_regime="hard_isolation", memory_mode="vector_rag"),
        "full_sharing_rag": ScaffoldConfig(sharing_regime="full_sharing", memory_mode="vector_rag"),
        "full_sharing_ttl": ScaffoldConfig(sharing_regime="full_sharing", memory_mode="ttl_eviction"),
    }

    runs = {
        name: [run_episode_in_sandbox(tr, profile, sc, mtl_params, seed=seed) for tr in test_traces]
        for name, sc in scaffolds.items()
    }

    high_churn_idx = [i for i, tr in enumerate(test_traces) if tr.metadata.get("high_churn", False)]
    low_churn_idx = [i for i, tr in enumerate(test_traces) if not tr.metadata.get("high_churn", False)]

    summary = {
        "all_protocol_ii": {k: {m: round(v, 2) for m, v in aggregate_metrics(eps).items()} for k, eps in runs.items()},
        "high_churn": {
            k: {m: round(v, 2) for m, v in aggregate_metrics([eps[i] for i in high_churn_idx]).items()}
            for k, eps in runs.items()
        },
        "low_churn": {
            k: {m: round(v, 2) for m, v in aggregate_metrics([eps[i] for i in low_churn_idx]).items()}
            for k, eps in runs.items()
        },
    }

    # Paired statistical tests for RQ1
    rag_succ = [100.0 * e.task_success for e in runs["full_sharing_rag"]]
    iso_succ = [100.0 * e.task_success for e in runs["hard_isolation"]]
    rag_stale = [100.0 * e.stale_citation_rate for e in runs["full_sharing_rag"]]
    iso_stale = [100.0 * e.stale_citation_rate for e in runs["hard_isolation"]]
    ttl_fresh = [100.0 * e.pass_fresh for e in runs["full_sharing_ttl"]]
    rag_fresh = [100.0 * e.pass_fresh for e in runs["full_sharing_rag"]]

    ci_succ = paired_bootstrap_ci(rag_succ, iso_succ, num_resamples=boot_resamples, seed=seed)
    ci_stale = paired_bootstrap_ci(rag_stale, iso_stale, num_resamples=boot_resamples, seed=seed)
    ci_ttl_fresh = paired_bootstrap_ci(ttl_fresh, rag_fresh, num_resamples=boot_resamples, seed=seed)

    summary["paired_tests"] = {
        "full_rag_vs_hard_iso_task_succ": {
            "delta_mean": round(ci_succ.mean, 2),
            "ci_low": round(ci_succ.ci_low, 2),
            "ci_high": round(ci_succ.ci_high, 2),
            "p_raw": round(wilcoxon_signed_rank_pvalue(rag_succ, iso_succ), 6),
        },
        "full_rag_vs_hard_iso_stale_cit": {
            "delta_mean": round(ci_stale.mean, 2),
            "ci_low": round(ci_stale.ci_low, 2),
            "ci_high": round(ci_stale.ci_high, 2),
            "p_raw": round(wilcoxon_signed_rank_pvalue(rag_stale, iso_stale), 6),
        },
        "ttl_vs_rag_pr_fresh": {
            "delta_mean": round(ci_ttl_fresh.mean, 2),
            "ci_low": round(ci_ttl_fresh.ci_low, 2),
            "ci_high": round(ci_ttl_fresh.ci_high, 2),
            "p_raw": round(wilcoxon_signed_rank_pvalue(ttl_fresh, rag_fresh), 6),
        },
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sec. 6.3 RQ1 Staleness vs. Sharing.")
    parser.add_argument("--num-traces", type=int, default=40)
    parser.add_argument("--output", type=str, default="results/rq1_staleness.json")
    args = parser.parse_args()

    out = run_rq1_staleness(num_traces=args.num_traces)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[RQ1 Staleness] Saved results to {out_path}")


if __name__ == "__main__":
    main()
