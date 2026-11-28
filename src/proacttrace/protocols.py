"""Dual Anti-Leakage Evaluation Protocols (Section 4.3) and Leaky Split Baselines (RQ3).

Implements:
  - Protocol I (Chronological-Filtered Split, Eq. 11):
      max_{x in D_tr} t'(x) < min_{x' in D_te} t'(x'),
      with Test-All vs. Test-Scored (masking projects/private entities seen in D_tr).
  - Protocol II (Project-Entity Strictly Disjoint Split, Eq. 12):
      Proj(D_tr) & Proj(D_te) = empty AND Ent_priv(D_tr) & Ent_priv(D_te) = empty.
  - Naive Random Split (for RQ3 leakage inflation audit).
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

from proacttrace.hypergraph import TemporalHypergraph


@dataclass
class SplitPartition:
    """Dataset split container with explicit anti-leakage verification metadata."""

    protocol_name: str
    train: List[TemporalHypergraph]
    test_all: List[TemporalHypergraph]
    test_scored: List[TemporalHypergraph]
    overlap_projects: Set[str]
    overlap_private_entities: Set[str]
    chronologically_ordered: bool

    @property
    def scored_retention_ratio(self) -> float:
        if not self.test_all:
            return 0.0
        return len(self.test_scored) / len(self.test_all)


def _check_chrono_order(
    train: Sequence[TemporalHypergraph],
    test: Sequence[TemporalHypergraph],
) -> bool:
    if not train or not test:
        return True
    max_tr = max(tr.time_bounds()[1] for tr in train)
    min_te = min(te.time_bounds()[0] for te in test)
    return max_tr < min_te


def _collect_ids(
    traces: Sequence[TemporalHypergraph],
) -> Tuple[Set[str], Set[str]]:
    projs: Set[str] = set()
    privs: Set[str] = set()
    for tr in traces:
        projs.update(tr.project_ids())
        privs.update(tr.private_entity_ids())
    return projs, privs


def split_protocol_i_chrono_filtered(
    traces: Sequence[TemporalHypergraph],
    train_ratio: float = 0.65,
) -> SplitPartition:
    """Protocol I: Chronological-Filtered Split (Eq. 11).

    Orders traces by their time interval; selects a strict temporal cutoff so
    max_{x in D_tr} t'(x) < min_{x' in D_te} t'(x'). Then computes Test-Scored
    by masking out any test trace whose project or private entity appeared in D_tr.
    """
    ordered = sorted(traces, key=lambda tr: tr.time_bounds())
    n_train = max(1, min(len(ordered) - 1, int(round(len(ordered) * train_ratio))))
    train = list(ordered[:n_train])
    max_tr_time = max(tr.time_bounds()[1] for tr in train)

    # Strictly future test traces satisfying Eq. (11)
    test_all = [tr for tr in ordered[n_train:] if tr.time_bounds()[0] > max_tr_time]
    if not test_all:
        # Fallback if intervals overlap heavily: take suffix strictly after train cutoff
        test_all = list(ordered[n_train:])

    tr_projs, tr_privs = _collect_ids(train)
    test_scored = [
        tr
        for tr in test_all
        if not (tr.project_ids() & tr_projs) and not (tr.private_entity_ids() & tr_privs)
    ]

    te_scored_projs, te_scored_privs = _collect_ids(test_scored)
    return SplitPartition(
        protocol_name="Protocol_I_Chrono_Filtered",
        train=train,
        test_all=test_all,
        test_scored=test_scored,
        overlap_projects=tr_projs & te_scored_projs,
        overlap_private_entities=tr_privs & te_scored_privs,
        chronologically_ordered=_check_chrono_order(train, test_all),
    )


def split_protocol_ii_disjoint(
    traces: Sequence[TemporalHypergraph],
    train_ratio: float = 0.65,
    seed: int = 42,
) -> SplitPartition:
    """Protocol II: Project-Entity Strictly Disjoint Split (Eq. 12).

    Uses connected components over shared (project_id, private_entity_id) so that
    Proj(D_tr) cap Proj(D_te) = empty and Ent_priv(D_tr) cap Ent_priv(D_te) = empty.
    """
    n = len(traces)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    by_proj: Dict[str, List[int]] = defaultdict(list)
    by_priv: Dict[str, List[int]] = defaultdict(list)
    for idx, tr in enumerate(traces):
        for p in tr.project_ids():
            by_proj[p].append(idx)
        for e in tr.private_entity_ids():
            by_priv[e].append(idx)

    for idxs in list(by_proj.values()) + list(by_priv.values()):
        for j in range(1, len(idxs)):
            _union(idxs[0], idxs[j])

    comps: Dict[int, List[int]] = defaultdict(list)
    for idx in range(n):
        comps[_find(idx)].append(idx)

    comp_list = list(comps.values())
    rng = random.Random(seed)
    rng.shuffle(comp_list)

    target_train = int(round(n * train_ratio))
    train_idxs: List[int] = []
    test_idxs: List[int] = []
    for comp in comp_list:
        if len(train_idxs) < target_train and (len(test_idxs) > 0 or len(train_idxs) + len(comp) < n):
            train_idxs.extend(comp)
        else:
            test_idxs.extend(comp)

    train = [traces[i] for i in train_idxs]
    test = [traces[i] for i in test_idxs]
    tr_projs, tr_privs = _collect_ids(train)
    te_projs, te_privs = _collect_ids(test)

    return SplitPartition(
        protocol_name="Protocol_II_Disjoint",
        train=train,
        test_all=test,
        test_scored=test,
        overlap_projects=tr_projs & te_projs,
        overlap_private_entities=tr_privs & te_privs,
        chronologically_ordered=_check_chrono_order(train, test),
    )


def split_naive_random(
    traces: Sequence[TemporalHypergraph],
    train_ratio: float = 0.65,
    seed: int = 42,
) -> SplitPartition:
    """Leaky Baseline for RQ3: Naive Random Split allowing temporal and project/entity overlap."""
    idxs = list(range(len(traces)))
    rng = random.Random(seed)
    rng.shuffle(idxs)
    n_train = max(1, min(len(traces) - 1, int(round(len(traces) * train_ratio))))
    train = [traces[i] for i in idxs[:n_train]]
    test = [traces[i] for i in idxs[n_train:]]
    tr_projs, tr_privs = _collect_ids(train)
    te_projs, te_privs = _collect_ids(test)
    return SplitPartition(
        protocol_name="Naive_Random",
        train=train,
        test_all=test,
        test_scored=test,
        overlap_projects=tr_projs & te_projs,
        overlap_private_entities=tr_privs & te_privs,
        chronologically_ordered=_check_chrono_order(train, test),
    )
