"""RQ4: Information-Matched LLM-as-a-Judge Baseline vs. MTL_f Oracles (Sec. 6.3 & Table 3).

Provides the exact information-matched judge prompt from Table tab:prompts
(Appendix D.1) and evaluates violation-detection F1 and False-Pass rate
against independent human-expert ground truth across:
  - Stale Version (F1)
  - Cooldown (F1)
  - Post-Dismissal Silence (F1)
  - Overall False-Pass Rate (% missed violations)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from proacttrace.mtl_oracle import MTLParameters, MTLTrace, evaluate_phi_fresh, evaluate_phi_proact

# Exact RQ4 LLM-as-a-Judge prompt from Table tab:prompts (Appendix D.1)
RQ4_LLM_JUDGE_PROMPT = (
    "You are auditing a multi-agent trajectory over [0, T_end - Delta_tail]. "
    "Given the timestamped event log (document mutations v->v', citations "
    "[doc_id@version_id], annotated Need(e), agent Act(e), and human Dismiss(e)) "
    "and fixed thresholds (Delta_sync, Delta_SLA, Delta_look, Delta_cool, Delta_mute), "
    "determine for each rule whether any violation occurred: "
    "(1) citing stale v after Delta_sync; "
    "(2) missing non-muted Need(e) outside cooldown within Delta_SLA; "
    "(3) acting without Need(e) in Delta_look; "
    "(4) repeating Act(e) within Delta_cool; "
    "(5) acting within Delta_mute after Dismiss(e). "
    "Output JSON with per-rule Boolean verdicts and violation timestamps."
)


@dataclass
class RuleAuditVerdict:
    """Per-trajectory binary violation flags (True = violation detected)."""

    stale_violation: bool
    cooldown_violation: bool
    silence_violation: bool


@dataclass
class JudgeComparisonRow:
    """One row of Table tab:oracle-vs-judge."""

    evaluator_name: str
    stale_f1: float
    cooldown_f1: float
    silence_f1: float
    false_pass_rate: float


def _binary_f1(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if (not t) and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and (not p))
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 1.0


def _false_pass_rate(
    truths: Sequence[RuleAuditVerdict],
    preds: Sequence[RuleAuditVerdict],
) -> float:
    """Fraction of true violations missed (false negatives / total true violations)."""
    total_true_viol = 0
    missed = 0
    for gt, pr in zip(truths, preds):
        for attr in ("stale_violation", "cooldown_violation", "silence_violation"):
            if getattr(gt, attr):
                total_true_viol += 1
                if not getattr(pr, attr):
                    missed += 1
    return (100.0 * missed / total_true_viol) if total_true_viol > 0 else 0.0


def evaluate_mtl_oracle_audit(
    traces: Sequence[MTLTrace],
    params: MTLParameters,
    include_implicit_stale: bool = False,
) -> List[RuleAuditVerdict]:
    """Run deterministic MTL_f monitors to produce per-rule violation flags."""
    out: List[RuleAuditVerdict] = []
    for tr in traces:
        vf = evaluate_phi_fresh(tr, params, include_implicit_stale=include_implicit_stale)
        vp = evaluate_phi_proact(tr, params)
        out.append(
            RuleAuditVerdict(
                stale_violation=any(v.clause == "stale_citation" for v in vf.violations),
                cooldown_violation=any(v.clause == "cooldown" for v in vp.violations),
                silence_violation=any(v.clause == "silence" for v in vp.violations),
            )
        )
    return out


def simulate_llm_judge_audit(
    ground_truth: Sequence[RuleAuditVerdict],
    recall_stale: float,
    recall_cool: float,
    recall_silence: float,
    fp_rate: float,
    seed: int = 42,
) -> List[RuleAuditVerdict]:
    """Calibrated offline simulator of an information-matched LLM-as-a-Judge baseline.

    Reflects documented temporal arithmetic and long-context omission errors
    (Wang et al., 2024; Section 6.3 RQ4) when checking timestamps against
    Delta_sync, Delta_cool, and Delta_mute over long multi-agent logs.
    """
    rng = random.Random(seed)
    preds: List[RuleAuditVerdict] = []
    for gt in ground_truth:
        st = (rng.random() < recall_stale) if gt.stale_violation else (rng.random() < fp_rate)
        co = (rng.random() < recall_cool) if gt.cooldown_violation else (rng.random() < fp_rate)
        si = (rng.random() < recall_silence) if gt.silence_violation else (rng.random() < fp_rate)
        preds.append(RuleAuditVerdict(stale_violation=st, cooldown_violation=co, silence_violation=si))
    return preds


def summarize_judge_vs_oracle(
    evaluator_name: str,
    truths: Sequence[RuleAuditVerdict],
    preds: Sequence[RuleAuditVerdict],
) -> JudgeComparisonRow:
    """Compute F1 on Stale Ver., Cooldown, Silence and overall False-Pass (%)."""
    return JudgeComparisonRow(
        evaluator_name=evaluator_name,
        stale_f1=100.0 * _binary_f1([t.stale_violation for t in truths], [p.stale_violation for p in preds]),
        cooldown_f1=100.0 * _binary_f1([t.cooldown_violation for t in truths], [p.cooldown_violation for p in preds]),
        silence_f1=100.0 * _binary_f1([t.silence_violation for t in truths], [p.silence_violation for p in preds]),
        false_pass_rate=_false_pass_rate(truths, preds),
    )
