"""Sec. 6.2 & Table 2: Main Benchmark Evaluation across Protocol I, Protocol II & Scaffolds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from proacttrace.annotation import compute_agreement_breakdown
from proacttrace.anonymizer import AnonymizationConfig, AnonymizationOperator
from proacttrace.metrics import aggregate_metrics, compute_corpus_statistics
from proacttrace.mtl_oracle import MTLParameters
from proacttrace.protocols import split_protocol_i_chrono_filtered, split_protocol_ii_disjoint
from proacttrace.scaffolds import (
    DEFAULT_MODEL_PROFILES,
    ScaffoldConfig,
    run_episode_in_sandbox,
)
from proacttrace.synthetic_corpus import generate_synthetic_corpus


def run_main_benchmark(
    num_traces: int = 40,
    num_seeds: int = 3,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Run Table 2 main benchmark evaluation and Table 1 corpus statistics."""
    raw_corpus = generate_synthetic_corpus(num_traces=num_traces, seed=seed)
    anon_op = AnonymizationOperator(AnonymizationConfig(k=2, eps_struct=0.12, seed=seed))
    corpus = [anon_op.apply(tr, seed=seed + i).anon_trace for i, tr in enumerate(raw_corpus)]

    p1 = split_protocol_i_chrono_filtered(corpus, train_ratio=0.65)
    p2 = split_protocol_ii_disjoint(corpus, train_ratio=0.65, seed=seed)
    mtl_params = MTLParameters()

    corpus_stats = {
        "full_corpus": compute_corpus_statistics(corpus),
        "protocol_i_train": compute_corpus_statistics(p1.train),
        "protocol_i_test_all": compute_corpus_statistics(p1.test_all),
        "protocol_i_test_scored": compute_corpus_statistics(p1.test_scored),
        "protocol_i_scored_retention_pct": round(100.0 * p1.scored_retention_ratio, 2),
        "protocol_ii_train": compute_corpus_statistics(p2.train),
        "protocol_ii_test": compute_corpus_statistics(p2.test_scored),
        "protocol_ii_zero_overlap": (len(p2.overlap_projects) == 0 and len(p2.overlap_private_entities) == 0),
    }

    agreement = [
        {
            "workflow_category": a.workflow_category,
            "need_kappa": round(a.need_kappa, 4),
            "predicate_kappa": round(a.predicate_kappa, 4),
            "unanimous_pct": round(a.unanimous_rate, 2),
        }
        for a in compute_agreement_breakdown(corpus)
    ]

    default_scaffold = ScaffoldConfig(
        sharing_regime="full_sharing",
        memory_mode="vector_rag",
        proactivity_level="balanced",
    )

    def _eval_split(traces, model_name: str, scaffold: ScaffoldConfig) -> Dict[str, float]:
        profile = DEFAULT_MODEL_PROFILES[model_name]
        all_eps = []
        for s in range(num_seeds):
            for tr in traces:
                all_eps.append(
                    run_episode_in_sandbox(
                        tr, profile, scaffold, mtl_params, seed=seed + s * 997
                    )
                )
        return {k: round(v, 2) for k, v in aggregate_metrics(all_eps).items()}

    p1_results = {
        m: _eval_split(p1.test_scored, m, default_scaffold)
        for m in DEFAULT_MODEL_PROFILES
    }
    p2_results = {
        m: _eval_split(p2.test_scored, m, default_scaffold)
        for m in DEFAULT_MODEL_PROFILES
    }

    best_model = "Prop.-Reason-1"
    scaffold_variations = {
        "Hard Isolation + Vector RAG": _eval_split(
            p2.test_scored,
            best_model,
            ScaffoldConfig(sharing_regime="hard_isolation", memory_mode="vector_rag", proactivity_level="balanced"),
        ),
        "Full Sharing + TTL Memory": _eval_split(
            p2.test_scored,
            best_model,
            ScaffoldConfig(sharing_regime="full_sharing", memory_mode="ttl_eviction", proactivity_level="balanced"),
        ),
        "Full Sharing + Conservative": _eval_split(
            p2.test_scored,
            best_model,
            ScaffoldConfig(sharing_regime="full_sharing", memory_mode="vector_rag", proactivity_level="conservative"),
        ),
        "Full Sharing + Aggressive": _eval_split(
            p2.test_scored,
            best_model,
            ScaffoldConfig(sharing_regime="full_sharing", memory_mode="vector_rag", proactivity_level="aggressive"),
        ),
    }

    return {
        "corpus_stats": corpus_stats,
        "inter_annotator_agreement": agreement,
        "protocol_i_scored": p1_results,
        "protocol_ii_disjoint": p2_results,
        "protocol_ii_scaffold_variations": scaffold_variations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sec. 6.2 Main Benchmark (Table 2).")
    parser.add_argument("--num-traces", type=int, default=40)
    parser.add_argument("--num-seeds", type=int, default=3)
    parser.add_argument("--output", type=str, default="results/main_benchmark.json")
    args = parser.parse_args()

    out = run_main_benchmark(num_traces=args.num_traces, num_seeds=args.num_seeds)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Main Benchmark] Saved results to {out_path}")


if __name__ == "__main__":
    main()
