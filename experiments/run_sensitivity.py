"""Appendix D.3: Temporal Window Sensitivity Sweeps & Holm-Bonferroni Stat Tests (Table 6)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from proacttrace.anonymizer import AnonymizationConfig, AnonymizationOperator
from proacttrace.metrics import aggregate_metrics
from proacttrace.mtl_oracle import MTLParameters
from proacttrace.protocols import split_protocol_i_chrono_filtered, split_protocol_ii_disjoint
from proacttrace.scaffolds import DEFAULT_MODEL_PROFILES, ScaffoldConfig, run_episode_in_sandbox
from proacttrace.stats import (
    holm_bonferroni_adjust,
    paired_bootstrap_ci,
    wilcoxon_signed_rank_pvalue,
)
from proacttrace.synthetic_corpus import generate_synthetic_corpus


def run_sensitivity_and_stat_tests(
    num_traces: int = 40,
    boot_resamples: int = 5000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Run temporal window sensitivity sweeps and full Table 6 Holm-Bonferroni tests."""
    raw_corpus = generate_synthetic_corpus(num_traces=num_traces, seed=seed)
    anon_op = AnonymizationOperator(AnonymizationConfig(k=2, eps_struct=0.12, seed=seed))
    corpus = [anon_op.apply(tr, seed=seed + i).anon_trace for i, tr in enumerate(raw_corpus)]

    p1_test = split_protocol_i_chrono_filtered(corpus).test_scored
    p2_test = split_protocol_ii_disjoint(corpus, seed=seed).test_scored

    profile = DEFAULT_MODEL_PROFILES["Prop.-Reason-1"]
    base_params = MTLParameters()

    # 1. Temporal window sensitivity sweeps (enforcing Delta_look >= Delta_SLA)
    sweep_configs = [
        ("default", MTLParameters(delta_sync=120, delta_sla=300, delta_look=360, delta_cool=600, delta_mute=1800)),
        ("tight_sync", MTLParameters(delta_sync=60, delta_sla=300, delta_look=360, delta_cool=600, delta_mute=1800)),
        ("relaxed_sync", MTLParameters(delta_sync=240, delta_sla=300, delta_look=360, delta_cool=600, delta_mute=1800)),
        ("tight_sla", MTLParameters(delta_sync=120, delta_sla=180, delta_look=240, delta_cool=600, delta_mute=1800)),
        ("relaxed_cool", MTLParameters(delta_sync=120, delta_sla=300, delta_look=360, delta_cool=300, delta_mute=1800)),
        ("strict_mute", MTLParameters(delta_sync=120, delta_sla=300, delta_look=360, delta_cool=600, delta_mute=3600)),
    ]
    default_sc = ScaffoldConfig(sharing_regime="full_sharing", memory_mode="vector_rag", proactivity_level="balanced")
    sweeps: Dict[str, Dict[str, float]] = {}
    for name, params in sweep_configs:
        eps = [run_episode_in_sandbox(tr, profile, default_sc, params, seed=seed) for tr in p2_test]
        sweeps[name] = {k: round(v, 2) for k, v in aggregate_metrics(eps).items()}

    # 2. Family of paired comparisons for Table tab:stat-tests with Holm-Bonferroni correction
    sc_rag = ScaffoldConfig("full_sharing", "vector_rag", "balanced")
    sc_iso = ScaffoldConfig("hard_isolation", "vector_rag", "balanced")
    sc_ttl = ScaffoldConfig("full_sharing", "ttl_eviction", "balanced")
    sc_cons = ScaffoldConfig("full_sharing", "vector_rag", "conservative")
    sc_agg = ScaffoldConfig("full_sharing", "vector_rag", "aggressive")

    ep_rag = [run_episode_in_sandbox(tr, profile, sc_rag, base_params, seed=seed) for tr in p2_test]
    ep_iso = [run_episode_in_sandbox(tr, profile, sc_iso, base_params, seed=seed) for tr in p2_test]
    ep_ttl = [run_episode_in_sandbox(tr, profile, sc_ttl, base_params, seed=seed) for tr in p2_test]
    ep_cons = [run_episode_in_sandbox(tr, profile, sc_cons, base_params, seed=seed) for tr in p2_test]
    ep_agg = [run_episode_in_sandbox(tr, profile, sc_agg, base_params, seed=seed) for tr in p2_test]

    comparisons = [
        ("Full Sharing vs. Hard Isolation (RQ1, P-II)", "Task Succ. (%)", [100 * e.task_success for e in ep_rag], [100 * e.task_success for e in ep_iso]),
        ("Full Sharing vs. Hard Isolation (RQ1, P-II)", "Stale Cit. (%)", [100 * e.stale_citation_rate for e in ep_rag], [100 * e.stale_citation_rate for e in ep_iso]),
        ("TTL Memory vs. Vector RAG (RQ1, P-II)", "PR(Phi_fresh) (%)", [100 * e.pass_fresh for e in ep_ttl], [100 * e.pass_fresh for e in ep_rag]),
        ("Aggressive vs. Conservative (RQ2, P-II)", "Eff. Cov. (%)", [100 * e.effective_coverage for e in ep_agg], [100 * e.effective_coverage for e in ep_cons]),
        ("Aggressive vs. Conservative (RQ2, P-II)", "Disturbance (%)", [100 * e.disturbance_rate for e in ep_agg], [100 * e.disturbance_rate for e in ep_cons]),
    ]

    raw_ps: List[float] = []
    stat_rows: List[Dict[str, Any]] = []
    for label, metric, va, vb in comparisons:
        ci = paired_bootstrap_ci(va, vb, num_resamples=boot_resamples, seed=seed)
        p_raw = wilcoxon_signed_rank_pvalue(va, vb)
        raw_ps.append(p_raw)
        stat_rows.append(
            {
                "comparison": label,
                "backbone": profile.model_id,
                "metric": metric,
                "delta_mean": round(ci.mean, 2),
                "ci_low": round(ci.ci_low, 2),
                "ci_high": round(ci.ci_high, 2),
                "p_raw": round(p_raw, 6),
            }
        )

    adj_ps = holm_bonferroni_adjust(raw_ps)
    for row, p_hb in zip(stat_rows, adj_ps):
        row["p_hb"] = round(p_hb, 6)

    return {
        "protocol_i_scored_count": len(p1_test),
        "protocol_ii_disjoint_count": len(p2_test),
        "temporal_sensitivity_sweeps": sweeps,
        "stat_tests_holm_bonferroni": stat_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run App. D.3 Sensitivity & Stat Tests.")
    parser.add_argument("--num-traces", type=int, default=40)
    parser.add_argument("--output", type=str, default="results/sensitivity_and_stats.json")
    args = parser.parse_args()

    out = run_sensitivity_and_stat_tests(num_traces=args.num_traces)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Sensitivity & Stats] Saved results to {out_path}")


if __name__ == "__main__":
    main()
