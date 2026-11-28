"""Sec. 5.3 & Figure 2: Empirical Privacy-Utility Audit Sweep.

Sweeps structural edit budget eps_struct over [0.00, 0.03, 0.06, 0.09, 0.12, 0.15, 0.20]
and computes:
  - Panel (a): Worst-case linkage risk Risk_link under Global Hungarian & Local MAP
  - Panel (b): Calibrated predicate disagreement eps_pred = g_hat(eps_struct) with 95% CI
  - Panel (c): Workload distribution fidelity D_JS(L, rho) & W_1 comparing
               Naive Redaction vs. Psi (no length-match) vs. Full Psi (eps_struct*)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from proacttrace.anonymizer import (
    AnonymizationConfig,
    AnonymizationOperator,
    naive_text_redaction,
)
from proacttrace.linkage_audit import (
    calibrate_predicate_disagreement,
    compute_js_divergence,
    compute_wasserstein_1,
    simulate_linkage_risk,
)
from proacttrace.stats import bootstrap_ci
from proacttrace.synthetic_corpus import generate_synthetic_corpus

DEFAULT_EPS_GRID = [0.00, 0.03, 0.06, 0.09, 0.12, 0.15, 0.20]


def run_privacy_audit(
    num_traces: int = 24,
    num_trials: int = 12,
    k: int = 2,
    eps_grid: List[float] | None = None,
    operating_eps: float = 0.12,
    delta_priv: float = 0.10,
    eps_dist: float = 0.05,
    boot_resamples: int = 2000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Execute full Section 5.3 privacy-utility audit."""
    grid = eps_grid if eps_grid is not None else list(DEFAULT_EPS_GRID)
    raw_traces = generate_synthetic_corpus(num_traces=num_traces, seed=seed)

    linkage_curve: List[Dict[str, float]] = []
    predicate_curve: List[Dict[str, float]] = []

    for eps in grid:
        op = AnonymizationOperator(
            AnonymizationConfig(k=k, eps_struct=eps, length_match=True, seed=seed)
        )
        # Panel (a): linkage risk across validation subset
        subset = raw_traces[: min(6, len(raw_traces))]
        h_risks = []
        m_risks = []
        for idx, tr in enumerate(subset):
            res = simulate_linkage_risk(
                tr,
                lambda raw_t, s, _op=op: _op.apply(raw_t, seed=s).anon_trace,
                num_trials=num_trials,
                seed=seed + idx * 17,
            )
            h_risks.append(res.hungarian_risk)
            m_risks.append(res.map_risk)

        linkage_curve.append(
            {
                "eps": eps,
                "hungarian": round(sum(h_risks) / max(len(h_risks), 1), 4),
                "map": round(sum(m_risks) / max(len(m_risks), 1), 4),
            }
        )

        # Panel (b): empirical predicate disagreement eps_pred = g_hat(eps_struct)
        anon_traces = [op.apply(tr, seed=seed + i).anon_trace for i, tr in enumerate(raw_traces)]
        overall_dis, per_trace_dis = calibrate_predicate_disagreement(raw_traces, anon_traces)
        ci = bootstrap_ci(per_trace_dis, num_resamples=boot_resamples, seed=seed)
        predicate_curve.append(
            {
                "eps": eps,
                "mean": round(overall_dis, 4),
                "lo": round(max(0.0, ci.ci_low), 4),
                "hi": round(min(1.0, ci.ci_high), 4),
            }
        )

    # Panel (c): Workload distribution fidelity D_JS and W_1 across 3 sanitization methods
    raw_pairs_per_trace = [tr.workload_pairs() for tr in raw_traces]

    op_full = AnonymizationOperator(
        AnonymizationConfig(k=k, eps_struct=operating_eps, length_match=True, seed=seed)
    )
    op_nolm = AnonymizationOperator(
        AnonymizationConfig(k=k, eps_struct=operating_eps, length_match=False, seed=seed)
    )

    variants = {
        "naive_redaction": [naive_text_redaction(tr, seed=seed + i) for i, tr in enumerate(raw_traces)],
        "psi_no_len_match": [op_nolm.apply(tr, seed=seed + i).anon_trace for i, tr in enumerate(raw_traces)],
        "psi_full": [op_full.apply(tr, seed=seed + i).anon_trace for i, tr in enumerate(raw_traces)],
    }

    dist_fidelity: Dict[str, Dict[str, float]] = {}
    for name, v_traces in variants.items():
        js_per_trace = [
            compute_js_divergence(raw_pairs_per_trace[i], v_traces[i].workload_pairs())
            for i in range(len(raw_traces))
        ]
        w1_per_trace = [
            compute_wasserstein_1(raw_pairs_per_trace[i], v_traces[i].workload_pairs())
            for i in range(len(raw_traces))
        ]
        js_ci = bootstrap_ci(js_per_trace, num_resamples=boot_resamples, seed=seed)
        w1_ci = bootstrap_ci(w1_per_trace, num_resamples=boot_resamples, seed=seed)
        dist_fidelity[name] = {
            "d_js_mean": round(js_ci.mean, 4),
            "d_js_ci_half": round(js_ci.half_width, 4),
            "w1_mean": round(w1_ci.mean, 4),
            "w1_ci_half": round(w1_ci.half_width, 4),
        }

    return {
        "config": {
            "num_traces": num_traces,
            "num_trials": num_trials,
            "k": k,
            "operating_eps": operating_eps,
            "delta_priv": delta_priv,
            "eps_dist": eps_dist,
        },
        "panel_a_linkage": linkage_curve,
        "panel_b_predicate": predicate_curve,
        "panel_c_distributional": dist_fidelity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sec. 5.3 Privacy-Utility Audit (Figure 2).")
    parser.add_argument("--num-traces", type=int, default=24)
    parser.add_argument("--num-trials", type=int, default=12)
    parser.add_argument("--boot-resamples", type=int, default=2000)
    parser.add_argument("--output", type=str, default="results/privacy_audit.json")
    args = parser.parse_args()

    out = run_privacy_audit(
        num_traces=args.num_traces,
        num_trials=args.num_trials,
        boot_resamples=args.boot_resamples,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Privacy Audit] Saved results to {out_path}")


if __name__ == "__main__":
    main()
