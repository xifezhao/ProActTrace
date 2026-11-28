"""Multi-Annotator Ground-Truth Protocol & Fleiss' Kappa (Sec. 5.2 & App. C.2)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence

from proacttrace.hypergraph import TemporalHypergraph


def fleiss_kappa(ratings_matrix: Sequence[Sequence[int]], num_categories: int = 2) -> float:
    """Compute Fleiss' kappa (Fleiss, 1971) for M raters across N items.

    Each row in `ratings_matrix` is a sequence of integer category votes in
    {0, ..., num_categories - 1} from M raters.
    """
    n_items = len(ratings_matrix)
    if n_items == 0:
        return 0.0
    m = len(ratings_matrix[0])
    if m <= 1:
        return 1.0

    counts: List[List[int]] = []
    for row in ratings_matrix:
        if len(row) != m:
            raise ValueError("All items must have the same number of rater votes M.")
        c = [0] * num_categories
        for v in row:
            c[int(v)] += 1
        counts.append(c)

    # Category proportions p_j
    total_votes = n_items * m
    p_j = [sum(row[j] for row in counts) / total_votes for j in range(num_categories)]
    p_e = sum(p * p for p in p_j)

    # Per-item agreement P_i
    p_i_list = [
        (sum(n_ij * n_ij for n_ij in row) - m) / (m * (m - 1))
        for row in counts
    ]
    p_bar = sum(p_i_list) / n_items

    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_bar - 1.0) < 1e-12 else 0.0
    return (p_bar - p_e) / (1.0 - p_e)


@dataclass
class AgreementSummary:
    """Per-category agreement metrics for Table tab:kappa-breakdown."""

    workflow_category: str
    need_kappa: float
    predicate_kappa: float
    unanimous_rate: float
    num_need_items: int
    num_predicate_items: int


def compute_agreement_breakdown(
    traces: Sequence[TemporalHypergraph],
) -> List[AgreementSummary]:
    """Compute Fleiss' kappa and unanimous consensus rate per workflow category and overall."""
    need_by_cat: Dict[str, List[Sequence[int]]] = defaultdict(list)
    pred_by_cat: Dict[str, List[Sequence[int]]] = defaultdict(list)

    all_need: List[Sequence[int]] = []
    all_pred: List[Sequence[int]] = []

    for tr in traces:
        cat = tr.workflow_category
        for ann in tr.annotations:
            if ann.rater_votes:
                need_by_cat[cat].append(ann.rater_votes)
                all_need.append(ann.rater_votes)
        for pred in tr.predicates:
            if pred.rater_votes:
                pred_by_cat[cat].append(pred.rater_votes)
                all_pred.append(pred.rater_votes)

    def _summarize(name: str, n_rows: List[Sequence[int]], p_rows: List[Sequence[int]]) -> AgreementSummary:
        combined = n_rows + p_rows
        unan = sum(1 for row in combined if len(set(row)) == 1) / max(len(combined), 1)
        return AgreementSummary(
            workflow_category=name,
            need_kappa=fleiss_kappa(n_rows, num_categories=2),
            predicate_kappa=fleiss_kappa(p_rows, num_categories=2),
            unanimous_rate=100.0 * unan,
            num_need_items=len(n_rows),
            num_predicate_items=len(p_rows),
        )

    summaries = [
        _summarize(cat, need_by_cat[cat], pred_by_cat[cat])
        for cat in sorted(set(need_by_cat) | set(pred_by_cat))
    ]
    summaries.append(_summarize("Overall Corpus", all_need, all_pred))
    return summaries
