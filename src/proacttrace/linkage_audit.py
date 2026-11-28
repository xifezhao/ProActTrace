"""Linkage-Attack Simulator and Distributional Fidelity Audit (Sec. 5.3 & App. B.3).

Implements:
  - Observable node feature representation z(v) = [d_in, d_out, h_{N_1}, a_time] (Eq. 10)
  - Local Posterior (MAP) attacker with temperature-calibrated softmax
  - Global Bipartite (Hungarian) attacker via exact O(n^3) Kuhn-Munkres assignment
  - Empirical Jensen-Shannon divergence D_JS(P_raw(L, rho) || P_anon(L, rho)) (Eq. 4)
  - Continuous 1-Wasserstein distance W_1 on standardized empirical point clouds
  - Empirical predicate disagreement calibration eps_pred = g_hat(eps_struct) (Eq. 6)
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

from proacttrace.hypergraph import (
    VALID_NODE_TYPES,
    VALID_RELATIONS,
    TemporalHypergraph,
)

# Canonical ordered feature schema for N_1(v)
_N1_KEYS: Tuple[Tuple[str, str, str], ...] = tuple(
    (direction, nt, rel)
    for direction in ("in", "out")
    for nt in sorted(VALID_NODE_TYPES)
    for rel in sorted(VALID_RELATIONS)
)


def extract_node_features(trace: TemporalHypergraph) -> Dict[str, List[float]]:
    """Build observable adversary feature vector z(v) in R^D for each node (Eq. 10).

    Components:
      - d_in(v), d_out(v)
      - h_{N_1}(v): count vector of adjacent typed nodes and relations
      - a_time(v): shift-invariant temporal activity profile (event count,
        normalized relative position in workspace horizon, local burstiness)
    """
    pairwise = trace.induced_pairwise_edges()
    t_min, t_max = trace.time_bounds()
    horizon = max(t_max - t_min, 1e-6)

    in_deg: Counter[str] = Counter()
    out_deg: Counter[str] = Counter()
    n1_counts: Dict[str, Counter[Tuple[str, str, str]]] = defaultdict(Counter)
    activity_times: Dict[str, List[float]] = defaultdict(list)

    for nid, node in trace.nodes.items():
        activity_times[nid].append(node.timestamp)

    for u, v, rel in pairwise:
        if u in trace.nodes and v in trace.nodes:
            out_deg[u] += 1
            in_deg[v] += 1
            n1_counts[v][("in", trace.nodes[u].node_type, rel)] += 1
            n1_counts[u][("out", trace.nodes[v].node_type, rel)] += 1

    for c in trace.invocations:
        for u in c.input_nodes:
            if u in trace.nodes:
                activity_times[u].append(c.timestamp)
        for u in c.output_nodes:
            if u in trace.nodes:
                activity_times[u].append(c.timestamp)

    features: Dict[str, List[float]] = {}
    for nid, node in trace.nodes.items():
        ts = sorted(activity_times[nid])
        ev_count = float(len(ts))
        # Coarse quantized temporal activity profile (4-bin workspace horizon quantile)
        # so fine-grained jitter/shift cannot trivially leak exact continuous timestamps
        rel_pos = math.floor(4.0 * (node.timestamp - t_min) / horizon) / 4.0
        if len(ts) >= 2:
            gaps = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
            mean_g = sum(gaps) / len(gaps)
            var_g = sum((g - mean_g) ** 2 for g in gaps) / len(gaps)
            std_g = math.sqrt(var_g)
            burstiness = round((std_g - mean_g) / (std_g + mean_g + 1e-6), 1)
        else:
            burstiness = 0.0

        vec = [float(in_deg[nid]), float(out_deg[nid])]
        c_n1 = n1_counts[nid]
        vec.extend(float(c_n1[k]) for k in _N1_KEYS)
        vec.extend([ev_count, rel_pos, burstiness])
        features[nid] = vec

    return features


def _standardize_by_type(
    nodes_ids: Sequence[str],
    features: Dict[str, List[float]],
) -> Dict[str, List[float]]:
    """Standardize feature coordinates to zero mean and unit variance."""
    if not nodes_ids:
        return {}
    dim = len(features[nodes_ids[0]])
    n = len(nodes_ids)
    means = [sum(features[nid][d] for nid in nodes_ids) / n for d in range(dim)]
    stds = []
    for d in range(dim):
        var = sum((features[nid][d] - means[d]) ** 2 for nid in nodes_ids) / max(n, 1)
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
    return {
        nid: [(features[nid][d] - means[d]) / stds[d] for d in range(dim)]
        for nid in nodes_ids
    }


def _euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def hungarian_min_cost_assignment(cost_matrix: List[List[float]]) -> List[int]:
    """Exact O(n^3) Hungarian algorithm for minimum-cost rectangular assignment.

    Given an n x m matrix (n <= m), returns list `assign` of length n where
    row i is matched to column `assign[i]`.
    """
    n = len(cost_matrix)
    if n == 0:
        return []
    m = len(cost_matrix[0])
    transposed = False
    if n > m:
        cost_matrix = [[cost_matrix[r][c] for r in range(n)] for c in range(m)]
        n, m = m, n
        transposed = True

    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost_matrix[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col = [-1] * n
    for j in range(1, m + 1):
        if p[j] > 0:
            row_to_col[p[j] - 1] = j - 1

    if not transposed:
        return row_to_col

    # Invert back for original n > m case
    orig_assign = [-1] * m
    for col_idx, orig_row in enumerate(row_to_col):
        orig_assign[orig_row] = col_idx
    return orig_assign


@dataclass
class LinkageAuditResult:
    """Empirical linkage-attack risk across Local MAP and Global Hungarian attackers."""

    hungarian_risk: float
    map_risk: float
    max_risk: float
    mean_hungarian_acc: float
    mean_map_acc: float
    num_trials: int


def evaluate_single_linkage_trial(
    raw_trace: TemporalHypergraph,
    anon_trace: TemporalHypergraph,
    lambda_adv: float = 0.5,
    rng: random.Random | None = None,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Run one trial of Local MAP and Global Hungarian attackers on (raw, anon).

    Returns per-raw-node identification indicator/probability dicts:
      (hungarian_hit_prob, map_hit_prob)
    where coarsened super-nodes representing m constituents cap disambiguation at 1/m.
    """
    if rng is None:
        rng = random.Random(0)

    raw_feats = extract_node_features(raw_trace)
    anon_feats = extract_node_features(anon_trace)

    # Map each anonymized node to its underlying raw node IDs
    anon_to_raws: Dict[str, List[str]] = {}
    for aid, anode in anon_trace.nodes.items():
        raw_id = anode.metadata.get("raw_node_id")
        if raw_id is not None:
            anon_to_raws[aid] = [raw_id]
        else:
            anon_to_raws[aid] = list(anode.constituent_ids)

    hungarian_hits: Dict[str, float] = {rid: 0.0 for rid in raw_trace.nodes}
    map_hits: Dict[str, float] = {rid: 0.0 for rid in raw_trace.nodes}

    # Attack within each node type independently (type-compatible matching)
    by_type_raw: Dict[str, List[str]] = defaultdict(list)
    by_type_anon: Dict[str, List[str]] = defaultdict(list)
    for rid, rnode in raw_trace.nodes.items():
        by_type_raw[rnode.node_type].append(rid)
    for aid, anode in anon_trace.nodes.items():
        by_type_anon[anode.node_type].append(aid)

    for ntype, r_ids in by_type_raw.items():
        a_ids = by_type_anon.get(ntype, [])
        if not r_ids or not a_ids:
            continue
        r_std = _standardize_by_type(r_ids, raw_feats)
        a_std = _standardize_by_type(a_ids, anon_feats)

        # Pairwise distance matrix D(v, v')
        dist_mat: List[List[float]] = [
            [_euclidean(r_std[rid], a_std[aid]) for aid in a_ids]
            for rid in r_ids
        ]

        # 1. Local Posterior (MAP) Attacker
        for j, aid in enumerate(a_ids):
            scores = [-(dist_mat[i][j] ** 2) / max(lambda_adv, 1e-6) for i in range(len(r_ids))]
            max_s = max(scores)
            best_indices = [i for i, s in enumerate(scores) if abs(s - max_s) <= 1e-9]
            chosen_i = rng.choice(best_indices)
            chosen_rid = r_ids[chosen_i]
            m_group = max(len(anon_trace.nodes[aid].constituent_ids), 1)
            if chosen_rid in anon_to_raws[aid]:
                map_hits[chosen_rid] = max(map_hits[chosen_rid], 1.0 / m_group)

        # 2. Global Bipartite (Hungarian) Attacker
        # Add tiny random tie-breaker so ties are broken uniformly at random
        perturbed_cost = [
            [dist_mat[i][j] + rng.uniform(0.0, 1e-7) for j in range(len(a_ids))]
            for i in range(len(r_ids))
        ]
        assignment = hungarian_min_cost_assignment(perturbed_cost)
        for i, j in enumerate(assignment):
            if j < 0 or j >= len(a_ids):
                continue
            rid = r_ids[i]
            aid = a_ids[j]
            m_group = max(len(anon_trace.nodes[aid].constituent_ids), 1)
            if rid in anon_to_raws[aid]:
                hungarian_hits[rid] = max(hungarian_hits[rid], 1.0 / m_group)

    return hungarian_hits, map_hits


def simulate_linkage_risk(
    raw_trace: TemporalHypergraph,
    anonymize_fn: Callable[[TemporalHypergraph, int], TemporalHypergraph],
    num_trials: int = 20,
    lambda_adv: float = 0.5,
    seed: int = 0,
) -> LinkageAuditResult:
    """Repeat randomized anonymization trials over R_sim runs and estimate Risk_link (Eq. 3)."""
    hung_sum: Dict[str, float] = {rid: 0.0 for rid in raw_trace.nodes}
    map_sum: Dict[str, float] = {rid: 0.0 for rid in raw_trace.nodes}

    for trial in range(num_trials):
        trial_seed = seed + trial * 37
        anon_trace = anonymize_fn(raw_trace, trial_seed)
        h_hits, m_hits = evaluate_single_linkage_trial(
            raw_trace,
            anon_trace,
            lambda_adv=lambda_adv,
            rng=random.Random(trial_seed + 999),
        )
        for rid in raw_trace.nodes:
            hung_sum[rid] += h_hits.get(rid, 0.0)
            map_sum[rid] += m_hits.get(rid, 0.0)

    denom = max(num_trials, 1)
    hung_probs = [v / denom for v in hung_sum.values()]
    map_probs = [v / denom for v in map_sum.values()]
    h_risk = max(hung_probs) if hung_probs else 0.0
    m_risk = max(map_probs) if map_probs else 0.0
    return LinkageAuditResult(
        hungarian_risk=h_risk,
        map_risk=m_risk,
        max_risk=max(h_risk, m_risk),
        mean_hungarian_acc=sum(hung_probs) / max(len(hung_probs), 1),
        mean_map_acc=sum(map_probs) / max(len(map_probs), 1),
        num_trials=num_trials,
    )


# ---------------------------------------------------------------------------
# Distributional Fidelity Audit: JS Divergence & 1-Wasserstein (App. B.3)
# ---------------------------------------------------------------------------


def compute_js_divergence(
    raw_pairs: Sequence[Tuple[float, float]],
    anon_pairs: Sequence[Tuple[float, float]],
    bins_L: int = 10,
    bins_rho: int = 10,
    laplace_alpha: float = 0.5,
) -> float:
    """Compute empirical Jensen-Shannon divergence D_JS(P_raw(L, rho) || P_anon(L, rho)) (Eq. 4).

    Prompt lengths L are discretized into bins_L log-spaced bins and prefix
    overlap ratios rho in [0, 1] into bins_rho uniform bins with additive
    Laplace smoothing laplace_alpha. Returns D_JS in [0, ln(2)] normalized to [0, 1] (base 2).
    """
    if not raw_pairs or not anon_pairs:
        return 0.0

    all_L = [max(1.0, p[0]) for p in raw_pairs] + [max(1.0, p[0]) for p in anon_pairs]
    log_min = math.log(min(all_L))
    log_max = math.log(max(all_L))
    if abs(log_max - log_min) < 1e-9:
        log_max = log_min + 1.0

    def _hist(pairs: Sequence[Tuple[float, float]]) -> List[float]:
        counts = [laplace_alpha] * (bins_L * bins_rho)
        for L, rho in pairs:
            lv = (math.log(max(1.0, L)) - log_min) / (log_max - log_min)
            bi = min(bins_L - 1, max(0, int(lv * bins_L)))
            bj = min(bins_rho - 1, max(0, int(min(1.0, max(0.0, rho)) * bins_rho)))
            counts[bi * bins_rho + bj] += 1.0
        total = sum(counts)
        return [c / total for c in counts]

    p = _hist(raw_pairs)
    q = _hist(anon_pairs)
    m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]

    def _kl(a: List[float], b: List[float]) -> float:
        return sum(ai * math.log2(ai / bi) for ai, bi in zip(a, b) if ai > 0 and bi > 0)

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def _wasserstein_1d(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Exact 1D 1-Wasserstein distance between two empirical distributions."""
    if not xs or not ys:
        return 0.0
    sx = sorted(xs)
    sy = sorted(ys)
    nx, ny = len(sx), len(sy)
    i = j = 0
    cdf_x = cdf_y = 0.0
    prev = min(sx[0], sy[0])
    w1 = 0.0
    while i < nx or j < ny:
        next_x = sx[i] if i < nx else float("inf")
        next_y = sy[j] if j < ny else float("inf")
        cur = min(next_x, next_y)
        w1 += abs(cdf_x - cdf_y) * (cur - prev)
        prev = cur
        while i < nx and sx[i] == cur:
            i += 1
            cdf_x = i / nx
        while j < ny and sy[j] == cur:
            j += 1
            cdf_y = j / ny
    return w1


def compute_wasserstein_1(
    raw_pairs: Sequence[Tuple[float, float]],
    anon_pairs: Sequence[Tuple[float, float]],
) -> float:
    """Continuous 1-Wasserstein distance between standardized (L, rho) clouds (App. B.3)."""
    if not raw_pairs or not anon_pairs:
        return 0.0
    all_L = [p[0] for p in raw_pairs] + [p[0] for p in anon_pairs]
    all_r = [p[1] for p in raw_pairs] + [p[1] for p in anon_pairs]
    mL = sum(all_L) / len(all_L)
    sL = math.sqrt(sum((x - mL) ** 2 for x in all_L) / len(all_L)) or 1.0
    mr = sum(all_r) / len(all_r)
    sr = math.sqrt(sum((x - mr) ** 2 for x in all_r) / len(all_r)) or 1.0

    w1_L = _wasserstein_1d([(p[0] - mL) / sL for p in raw_pairs], [(p[0] - mL) / sL for p in anon_pairs])
    w1_r = _wasserstein_1d([(p[1] - mr) / sr for p in raw_pairs], [(p[1] - mr) / sr for p in anon_pairs])
    return 0.5 * (w1_L + w1_r)


def calibrate_predicate_disagreement(
    raw_traces: Sequence[TemporalHypergraph],
    anon_traces: Sequence[TemporalHypergraph],
) -> Tuple[float, List[float]]:
    """Empirically calibrate eps_pred = g_hat(eps_struct) on F_struct (Eq. 6).

    Returns (overall_disagreement_rate, per_trace_disagreement_rates).
    """
    per_trace: List[float] = []
    total_preds = 0
    total_disagree = 0
    for raw_t, anon_t in zip(raw_traces, anon_traces):
        anon_by_id = {p.pred_id: p for p in anon_t.predicates}
        t_dis = 0
        t_cnt = 0
        for p_raw in raw_t.predicates:
            p_anon = anon_by_id.get(p_raw.pred_id)
            if p_anon is None:
                continue
            v_raw = raw_t.evaluate_predicate(p_raw)
            v_anon = anon_t.evaluate_predicate(p_anon)
            t_cnt += 1
            total_preds += 1
            if v_raw != v_anon:
                t_dis += 1
                total_disagree += 1
        if t_cnt > 0:
            per_trace.append(t_dis / t_cnt)
    overall = (total_disagree / total_preds) if total_preds > 0 else 0.0
    return overall, per_trace
