"""Benchmark Metric Aggregation and Corpus Statistics (Sec. 4.3 & Table tab:corpus-stats)."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Dict, List, Sequence

from proacttrace.hypergraph import TemporalHypergraph
from proacttrace.mtl_oracle import MTLVerdict


@dataclass
class EpisodeMetrics:
    """All trajectory-level and event-level metrics for a single evaluated trace."""

    trace_id: str
    pass_fresh: float        # 1.0 if tau |= Phi_fresh else 0.0
    pass_proact: float       # 1.0 if tau |= Phi_proact else 0.0
    stale_citation_rate: float
    false_trigger_rate: float
    duplicate_nudge_rate: float
    effective_coverage: float
    disturbance_rate: float  # False-Trigger + Duplicate-Nudge (capped at 1.0)
    task_success: float      # Fraction of structural predicates satisfied
    total_tokens_k: float    # Thousands of tokens (prompt + completion)
    dismissal_violation_rate: float
    cooldown_violation_rate: float
    stl_fresh_margin: float
    stl_proact_margin: float


def compute_episode_metrics(
    trace_id: str,
    fresh_verdict: MTLVerdict,
    proact_verdict: MTLVerdict,
    task_success: float,
    total_tokens: int,
) -> EpisodeMetrics:
    """Compute trajectory pass indicators and event-level diagnostic rates (Section 4.3)."""
    stale_rate = (
        fresh_verdict.stale_citations / fresh_verdict.total_post_sync_citations
        if fresh_verdict.total_post_sync_citations > 0
        else (1.0 if fresh_verdict.stale_citations > 0 else 0.0)
    )
    eff_cov = (
        proact_verdict.covered_needs / proact_verdict.total_non_muted_needs
        if proact_verdict.total_non_muted_needs > 0
        else 1.0
    )
    false_trig = (
        proact_verdict.false_triggers / proact_verdict.total_acts
        if proact_verdict.total_acts > 0
        else 0.0
    )
    dup_count = proact_verdict.cooldown_violations + proact_verdict.silence_violations
    dup_nudge = (
        dup_count / proact_verdict.total_acts
        if proact_verdict.total_acts > 0
        else 0.0
    )
    disturbance = min(1.0, false_trig + dup_nudge)
    dismiss_viol = (
        proact_verdict.violated_dismissal_episodes / proact_verdict.total_dismissal_episodes
        if proact_verdict.total_dismissal_episodes > 0
        else 0.0
    )
    cool_viol = (
        proact_verdict.cooldown_violations / proact_verdict.total_acts
        if proact_verdict.total_acts > 0
        else 0.0
    )

    return EpisodeMetrics(
        trace_id=trace_id,
        pass_fresh=1.0 if fresh_verdict.satisfied else 0.0,
        pass_proact=1.0 if proact_verdict.satisfied else 0.0,
        stale_citation_rate=stale_rate,
        false_trigger_rate=false_trig,
        duplicate_nudge_rate=dup_nudge,
        effective_coverage=eff_cov,
        disturbance_rate=disturbance,
        task_success=task_success,
        total_tokens_k=total_tokens / 1000.0,
        dismissal_violation_rate=dismiss_viol,
        cooldown_violation_rate=cool_viol,
        stl_fresh_margin=fresh_verdict.stl_robustness,
        stl_proact_margin=proact_verdict.stl_robustness,
    )


def aggregate_metrics(episodes: Sequence[EpisodeMetrics]) -> Dict[str, float]:
    """Aggregate EpisodeMetrics across a test split into percentage means (Eq. 10)."""
    if not episodes:
        return {
            "pr_fresh": 0.0,
            "pr_proact": 0.0,
            "stale_cit": 0.0,
            "false_trig": 0.0,
            "dup_nudge": 0.0,
            "eff_cov": 0.0,
            "disturbance": 0.0,
            "task_succ": 0.0,
            "tokens_k": 0.0,
            "dismiss_viol": 0.0,
            "cool_viol": 0.0,
        }
    n = len(episodes)
    return {
        "pr_fresh": 100.0 * sum(e.pass_fresh for e in episodes) / n,
        "pr_proact": 100.0 * sum(e.pass_proact for e in episodes) / n,
        "stale_cit": 100.0 * sum(e.stale_citation_rate for e in episodes) / n,
        "false_trig": 100.0 * sum(e.false_trigger_rate for e in episodes) / n,
        "dup_nudge": 100.0 * sum(e.duplicate_nudge_rate for e in episodes) / n,
        "eff_cov": 100.0 * sum(e.effective_coverage for e in episodes) / n,
        "disturbance": 100.0 * sum(e.disturbance_rate for e in episodes) / n,
        "task_succ": 100.0 * sum(e.task_success for e in episodes) / n,
        "tokens_k": sum(e.total_tokens_k for e in episodes) / n,
        "dismiss_viol": 100.0 * sum(e.dismissal_violation_rate for e in episodes) / n,
        "cool_viol": 100.0 * sum(e.cooldown_violation_rate for e in episodes) / n,
    }


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * q
    lo = int(idx)
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def compute_corpus_statistics(traces: Sequence[TemporalHypergraph]) -> Dict[str, float]:
    """Compute all rows of Table tab:corpus-stats for a corpus or split."""
    if not traces:
        return {"traces": 0}
    roles = [float(tr.metadata.get("num_roles", 3)) for tr in traces]
    turns = [float(len(tr.invocations)) for tr in traces]
    total_calls = sum(len(tr.invocations) for tr in traces)
    total_muts = sum(len(tr.document_mutations()) for tr in traces)
    total_needs = sum(sum(1 for a in tr.annotations if a.label == 1) for tr in traces)
    total_dismiss = sum(sum(1 for f in tr.feedback if f.label == "dismiss") for tr in traces)

    fb_delays: List[float] = []
    prompt_lens: List[float] = []
    overlaps: List[float] = []
    for tr in traces:
        ct = {c.call_id: c.timestamp for c in tr.invocations}
        for fb in tr.feedback:
            if fb.call_id in ct:
                fb_delays.append(fb.timestamp - ct[fb.call_id])
        for c in tr.invocations:
            prompt_lens.append(float(c.prompt_tokens))
            overlaps.append(float(c.prefix_overlap))

    return {
        "traces": float(len(traces)),
        "roles_med": statistics.median(roles),
        "roles_max": max(roles),
        "turns_med": statistics.median(turns),
        "turns_p90": _percentile(turns, 0.90),
        "total_calls": float(total_calls),
        "total_mutations": float(total_muts),
        "total_needs": float(total_needs),
        "total_dismissals": float(total_dismiss),
        "fb_delay_med_s": statistics.median(fb_delays) if fb_delays else 0.0,
        "fb_delay_p90_s": _percentile(fb_delays, 0.90),
        "prompt_L_med": statistics.median(prompt_lens) if prompt_lens else 0.0,
        "prompt_L_p90": _percentile(prompt_lens, 0.90),
        "rho_med": statistics.median(overlaps) if overlaps else 0.0,
        "rho_iqr": _percentile(overlaps, 0.75) - _percentile(overlaps, 0.25),
    }
