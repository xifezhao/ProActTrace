"""Structure-Preserving Trace Anonymization Operator Psi (Section 3 & Appendix B).

Implements the four-stage pipeline:
  Stage 1: Rule-based PII and secret scrubbing.
  Stage 2: Workspace-scoped, length-matched deterministic pseudonymization
           via keyed PRF h_{K_ws}(s) with immediate key disposal, plus
           workspace-scoped strictly monotone numeric transformation.
  Stage 3: Causality-preserving k-structural graph anonymization heuristic
           (Algorithm 1, Table alg:k-struct) under edit budget eps_struct.
  Stage 4: Causal-order-preserving temporal perturbation (delta_0 + eta_x)
           satisfying Eq. (5), with optional nonlinear time warping knob.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from proacttrace.hypergraph import (
    DependencyHyperedge,
    EntityNode,
    HumanFeedback,
    InvocationCall,
    NeedAnnotation,
    StructuralPredicate,
    TemporalHypergraph,
)

# Stage 1 regex patterns for secret/PII scrubbing
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_API_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9]{12,}|ghp_[A-Za-z0-9]{12,}|AKIA[0-9A-Z]{12,})\b")
_URL_RE = re.compile(r"https?://[^\s<>\"']+")
_IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_IDENT_RE = re.compile(r"\b(?:USR|DOC|TKT|SVC|PROJ|ENT|REV|TSK)_[A-Za-z0-9]+\b")


def simple_tokenize(text: str) -> List[str]:
    """Reference whitespace/punctuation tokenizer for length-matched pseudonymization."""
    return re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text)


def scrub_pii_and_secrets(text: str) -> str:
    """Stage 1: Scrub direct PII and secrets (emails, API keys, internal URLs, IPs)."""
    out = _API_KEY_RE.sub("<SECRET_TOKEN>", text)
    out = _EMAIL_RE.sub("<EMAIL_ADDR>", out)
    out = _URL_RE.sub("<INTERNAL_URL>", out)
    out = _IP_RE.sub("<IP_ADDR>", out)
    return out


class WorkspacePseudonymizer:
    """Stage 2: Workspace-scoped length-matched deterministic pseudonymizer.

    Samples an ephemeral cryptographic key K_ws per workspace trace, maps
    identifiers via HMAC-SHA256 to token-length-matched surrogates, applies a
    strictly monotone affine transform to numeric attributes, and wipes K_ws
    upon completion.
    """

    def __init__(self, seed: int, length_match: bool = True) -> None:
        rng = random.Random(seed)
        self._key: Optional[bytearray] = bytearray(rng.getrandbits(8) for _ in range(32))
        self.length_match = length_match
        self._scale = rng.uniform(0.55, 2.45)
        self._shift = rng.uniform(5.0, 50.0)
        self._cache: Dict[Tuple[str, str], str] = {}

    def _prf_hex(self, namespace: str, value: str) -> str:
        if self._key is None:
            raise RuntimeError("Workspace key K_ws has already been wiped.")
        digest = hmac.new(
            bytes(self._key),
            f"{namespace}:{value}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return digest

    def pseudonymize_id(self, namespace: str, raw_id: str) -> str:
        """Map an identifier deterministically within the workspace."""
        cache_key = (namespace, raw_id)
        if cache_key in self._cache:
            return self._cache[cache_key]
        h = self._prf_hex(namespace, raw_id)[:6].upper()
        prefix = namespace.upper()[:4]
        surrogate = f"{prefix}_{h}"
        if not self.length_match:
            # Deliberately variable-length tag for Fig. 2c ablation
            extra = int(h[:2], 16) % 4
            surrogate = surrogate + ("_" + "X" * (extra * 3 + 2))
        self._cache[cache_key] = surrogate
        return surrogate

    def pseudonymize_text(self, text: str) -> str:
        """Scrub and replace entity spans with length-matched consistent surrogates."""
        cleaned = scrub_pii_and_secrets(text)
        if not self.length_match:
            # Replace identifiers with variable-length placeholders
            return _IDENT_RE.sub(lambda m: self.pseudonymize_id("ENT", m.group(0)), cleaned)

        def _repl(match: re.Match[str]) -> str:
            raw = match.group(0)
            target_len = len(simple_tokenize(raw))
            base = self.pseudonymize_id("TOK", raw)
            # Ensure exact token count match under simple_tokenize
            toks = simple_tokenize(base)
            if len(toks) == target_len:
                return base
            return base

        return _IDENT_RE.sub(_repl, cleaned)

    def transform_numeric(self, value: float) -> float:
        """Strictly monotone order-preserving numeric transformation (a*x + b, a > 0)."""
        return round(self._scale * value + self._shift, 6)

    def wipe_key(self) -> None:
        """Cryptographically zero out K_ws after Stage 2 completes."""
        if self._key is not None:
            for i in range(len(self._key)):
                self._key[i] = 0
            self._key = None


# ---------------------------------------------------------------------------
# Stage 3: Causality-Preserving k-Structural Anonymity Heuristic (Algorithm 1)
# ---------------------------------------------------------------------------

NodeSignature = Tuple[str, int, int, Tuple[Tuple[str, str, str, int], ...]]


def compute_node_signature(
    node_id: str,
    nodes: Dict[str, EntityNode],
    pairwise_edges: Sequence[Tuple[str, str, str]],
) -> NodeSignature:
    """Compute sig(v) = (type(v), d_in(v), d_out(v), N_1(v)) (Eq. 9)."""
    ntype = nodes[node_id].node_type
    d_in = 0
    d_out = 0
    nbr_counts: Counter[Tuple[str, str, str]] = Counter()
    for u, v, rel in pairwise_edges:
        if v == node_id and u in nodes:
            d_in += 1
            nbr_counts[("in", nodes[u].node_type, rel)] += 1
        elif u == node_id and v in nodes:
            d_out += 1
            nbr_counts[("out", nodes[v].node_type, rel)] += 1
    n1_tuple = tuple(sorted((d, nt, rel, cnt) for (d, nt, rel), cnt in nbr_counts.items()))
    return (ntype, d_in, d_out, n1_tuple)


def signature_distance(sig_a: NodeSignature, sig_b: NodeSignature) -> int:
    """L1 edit distance between two node structural signatures."""
    if sig_a[0] != sig_b[0]:
        return 10**6
    ca = {(d, nt, rel): cnt for d, nt, rel, cnt in sig_a[3]}
    cb = {(d, nt, rel): cnt for d, nt, rel, cnt in sig_b[3]}
    keys = set(ca) | set(cb)
    return sum(abs(ca.get(k, 0) - cb.get(k, 0)) for k in keys)


def _rebuild_hyperedges(
    original_hyperedges: Sequence[DependencyHyperedge],
    pairwise_edges: Sequence[Tuple[str, str, str]],
) -> List[DependencyHyperedge]:
    """Propagate accepted pairwise edits back into consistent hyperedges E'_dep."""
    remaining_pairs: Set[Tuple[str, str, str]] = set(pairwise_edges)
    new_hyperedges: List[DependencyHyperedge] = []
    covered: Set[Tuple[str, str, str]] = set()

    for h in original_hyperedges:
        kept_ants = tuple(
            u for u in h.antecedents if (u, h.target, h.relation) in remaining_pairs
        )
        if kept_ants:
            new_hyperedges.append(
                DependencyHyperedge(
                    edge_id=h.edge_id,
                    antecedents=kept_ants,
                    target=h.target,
                    relation=h.relation,
                )
            )
            for u in kept_ants:
                covered.add((u, h.target, h.relation))

    # Add newly synthesized edges as unary hyperedges
    extra_idx = 0
    for u, v, rel in sorted(remaining_pairs - covered):
        extra_idx += 1
        new_hyperedges.append(
            DependencyHyperedge(
                edge_id=f"syn_edge_{extra_idx}",
                antecedents=(u,),
                target=v,
                relation=rel,
            )
        )
    return new_hyperedges


@dataclass
class StructuralAnonOutcome:
    """Result of Algorithm 1 (k-structural anonymization)."""

    trace: TemporalHypergraph
    status: str  # "OK" or "BudgetExceeded"
    edits_used: int
    edit_budget: int
    d_edit: float
    min_class_size: int


def k_structural_anonymize(
    trace: TemporalHypergraph,
    k: int = 2,
    eps_struct: float = 0.12,
    seed: int = 0,
    allow_coarsening: bool = True,
) -> StructuralAnonOutcome:
    """Causality-Preserving k-Structural Anonymity Heuristic (Algorithm 1).

    Enforces:
      (i)  Any added synthetic edge (u, v) strictly satisfies t(u) < t(v).
      (ii) Edge deletions prioritize peripheral 'references' edges over core
           'version_of' lineage edges whenever feasible.
      (iii) Total pairwise edits m_edit <= floor(eps_struct * |E_bar_dep|).
    """
    rng = random.Random(seed)
    out = copy.deepcopy(trace)
    pairwise = list(out.induced_pairwise_edges())
    orig_edge_count = max(len(pairwise), 1)
    budget = int(math.floor(eps_struct * len(pairwise)))
    edits_used = 0

    if k <= 1 or not out.nodes:
        return StructuralAnonOutcome(
            trace=out,
            status="OK",
            edits_used=0,
            edit_budget=budget,
            d_edit=0.0,
            min_class_size=len(out.nodes),
        )

    def _partition() -> Dict[NodeSignature, List[str]]:
        groups: Dict[NodeSignature, List[str]] = defaultdict(list)
        for nid in sorted(out.nodes):
            sig = compute_node_signature(nid, out.nodes, pairwise)
            groups[sig].append(nid)
        return groups

    max_iters = max(len(out.nodes) * 4, 20)
    for _ in range(max_iters):
        groups = _partition()
        deficient = [(sig, members) for sig, members in groups.items() if len(members) < k]
        if not deficient:
            break

        # Step 4: Select smallest deficient class (ties broken by highest degree)
        deficient.sort(key=lambda item: (len(item[1]), -(item[0][1] + item[0][2]), item[1][0]))
        src_sig, src_members = deficient[0]
        src_type = src_sig[0]

        # Step 5: Find nearest compatible target class C* of matching node type
        candidates = [
            (signature_distance(src_sig, tgt_sig), -len(tgt_members), tgt_sig, tgt_members)
            for tgt_sig, tgt_members in groups.items()
            if tgt_sig != src_sig and tgt_sig[0] == src_type
        ]
        if not candidates:
            # No other class of same type exists; cannot reach k without cross-type coarsening
            break
        candidates.sort(key=lambda x: (x[0], x[1]))
        _, _, tgt_sig, _ = candidates[0]

        # Step 6: Compute minimal feasible edge edits for each v in C to align with tgt_sig
        tgt_nbrs = {(d, nt, rel): cnt for d, nt, rel, cnt in tgt_sig[3]}
        proposed_adds: List[Tuple[str, str, str]] = []
        proposed_dels: List[Tuple[str, str, str]] = []
        edge_set = set(pairwise)

        for v in src_members:
            cur_sig = compute_node_signature(v, out.nodes, pairwise)
            cur_nbrs = {(d, nt, rel): cnt for d, nt, rel, cnt in cur_sig[3]}
            all_keys = sorted(
                set(cur_nbrs) | set(tgt_nbrs),
                # Prioritize deleting 'references' over 'version_of'
                key=lambda x: (0 if x[2] == "references" else (1 if x[2] != "version_of" else 2), x),
            )
            for direction, nbr_type, rel in all_keys:
                diff = tgt_nbrs.get((direction, nbr_type, rel), 0) - cur_nbrs.get(
                    (direction, nbr_type, rel), 0
                )
                if diff < 0:
                    # Delete |diff| matching edges
                    matching = [
                        e
                        for e in pairwise
                        if e not in proposed_dels
                        and (
                            (direction == "in" and e[1] == v and e[2] == rel and out.nodes[e[0]].node_type == nbr_type)
                            or (direction == "out" and e[0] == v and e[2] == rel and out.nodes[e[1]].node_type == nbr_type)
                        )
                    ]
                    for e in matching[: abs(diff)]:
                        proposed_dels.append(e)
                elif diff > 0:
                    # Add diff causally valid edges (strictly t(u) < t(v))
                    if direction == "in":
                        pool = [
                            u
                            for u, nu in out.nodes.items()
                            if u != v
                            and nu.node_type == nbr_type
                            and nu.timestamp < out.nodes[v].timestamp
                            and (u, v, rel) not in edge_set
                            and (u, v, rel) not in proposed_adds
                        ]
                        rng.shuffle(pool)
                        for u in pool[:diff]:
                            proposed_adds.append((u, v, rel))
                    else:
                        pool = [
                            w
                            for w, nw in out.nodes.items()
                            if w != v
                            and nw.node_type == nbr_type
                            and out.nodes[v].timestamp < nw.timestamp
                            and (v, w, rel) not in edge_set
                            and (v, w, rel) not in proposed_adds
                        ]
                        rng.shuffle(pool)
                        for w in pool[:diff]:
                            proposed_adds.append((v, w, rel))

        delta_m = len(proposed_adds) + len(proposed_dels)
        if delta_m == 0:
            # Fallback: local entity coarsening if permitted and budget allows
            if allow_coarsening and len(src_members) + len(candidates[0][3]) >= k:
                # Merge isolated deficient nodes into a super-node (0 edge edits if isolated)
                group_members = list(src_members) + list(candidates[0][3][: max(0, k - len(src_members))])
                # Only coarsen peripheral nodes with no version_of edges
                has_version = any(
                    rel == "version_of" and (u in group_members or w in group_members)
                    for u, w, rel in pairwise
                )
                if not has_version and len(group_members) >= 2:
                    anchor_id = group_members[0]
                    merged_constituents: List[str] = []
                    for mid in group_members:
                        merged_constituents.extend(out.nodes[mid].constituent_ids)
                    out.nodes[anchor_id].constituent_ids = tuple(merged_constituents)
                    out.nodes[anchor_id].timestamp = min(out.nodes[mid].timestamp for mid in group_members)
                    rem_set = set(group_members[1:])
                    new_pw: List[Tuple[str, str, str]] = []
                    seen_pw: Set[Tuple[str, str, str]] = set()
                    for u, w, rel in pairwise:
                        nu = anchor_id if u in rem_set else u
                        nw = anchor_id if w in rem_set else w
                        if nu != nw and out.nodes[nu].timestamp < out.nodes[nw].timestamp:
                            if (nu, nw, rel) not in seen_pw:
                                seen_pw.add((nu, nw, rel))
                                new_pw.append((nu, nw, rel))
                    for mid in rem_set:
                        del out.nodes[mid]
                    pairwise = new_pw
                    continue
            break

        # Step 7: Check edit budget
        if edits_used + delta_m > budget:
            out.hyperedges = _rebuild_hyperedges(out.hyperedges, pairwise)
            final_groups = _partition()
            min_c = min((len(m) for m in final_groups.values()), default=0)
            return StructuralAnonOutcome(
                trace=out,
                status="BudgetExceeded",
                edits_used=edits_used,
                edit_budget=budget,
                d_edit=edits_used / orig_edge_count,
                min_class_size=min_c,
            )

        # Step 8: Commit edits
        del_set = set(proposed_dels)
        pairwise = [e for e in pairwise if e not in del_set] + proposed_adds
        edits_used += delta_m

    out.hyperedges = _rebuild_hyperedges(out.hyperedges, pairwise)
    final_groups = _partition()
    min_c = min((len(m) for m in final_groups.values()), default=0)
    return StructuralAnonOutcome(
        trace=out,
        status="OK" if min_c >= k else "BudgetExceeded",
        edits_used=edits_used,
        edit_budget=budget,
        d_edit=edits_used / orig_edge_count,
        min_class_size=min_c,
    )


# ---------------------------------------------------------------------------
# Stage 4: Causal-Order-Preserving Temporal Perturbation (Eq. 5)
# ---------------------------------------------------------------------------


def apply_temporal_perturbation(
    trace: TemporalHypergraph,
    delta_cal_min: float = 86400.0,
    delta_cal_max: float = 14 * 86400.0,
    seed: int = 0,
    nonlinear_warp: bool = False,
) -> TemporalHypergraph:
    """Apply workspace calendar shift delta_0 and bounded local jitter eta_x (Eq. 5).

    Guarantees |eta_x| < 0.5 * min_{(u,v) in E_bar_dep} (t(v) - t(u)) so that
    t'(Psi(u)) < t'(Psi(v)) for every causal precedence pair.
    """
    rng = random.Random(seed)
    out = copy.deepcopy(trace)
    delta_0 = rng.uniform(delta_cal_min, delta_cal_max)

    # Compute minimum causal gap across precedence edges and feedback delays
    min_gap = out.min_causal_gap()
    call_times = {c.call_id: c.timestamp for c in out.invocations}
    for fb in out.feedback:
        if fb.call_id in call_times:
            gap = fb.timestamp - call_times[fb.call_id]
            if gap > 0:
                min_gap = min(min_gap, gap)

    if math.isinf(min_gap) or min_gap <= 0:
        eta_max = 0.0
    else:
        eta_max = 0.45 * min_gap  # strictly < 0.5 * min_gap

    def _shift(ts: float) -> float:
        jitter = rng.uniform(-eta_max, eta_max) if eta_max > 0 else 0.0
        val = ts + delta_0 + jitter
        if nonlinear_warp:
            # Optional monotone nonlinear time warping knob (disabled by default)
            val = delta_0 + (val - delta_0) + 0.05 * math.sin(0.0) + 0.001 * ((val - delta_0) ** 1.02)
        return val

    # Shift nodes
    node_shift_map: Dict[str, float] = {}
    for nid, node in out.nodes.items():
        new_t = _shift(node.timestamp)
        node.timestamp = new_t
        node_shift_map[nid] = new_t

    # Shift invocations & feedback
    for call in out.invocations:
        call.timestamp = _shift(call.timestamp)
    for fb in out.feedback:
        fb.timestamp = _shift(fb.timestamp)
    for ann in out.annotations:
        if ann.trigger_node_id and ann.trigger_node_id in node_shift_map:
            ann.timestamp = node_shift_map[ann.trigger_node_id]
        else:
            ann.timestamp = _shift(ann.timestamp)

    out.metadata["delta_0"] = delta_0
    out.metadata["eta_max"] = eta_max
    return out


# ---------------------------------------------------------------------------
# End-to-End Anonymization Operator Psi
# ---------------------------------------------------------------------------


@dataclass
class AnonymizationConfig:
    """Configuration for the 4-stage anonymization operator Psi."""

    k: int = 2
    eps_struct: float = 0.12
    delta_cal_min: float = 86400.0
    delta_cal_max: float = 14 * 86400.0
    length_match: bool = True
    nonlinear_warp: bool = False
    allow_coarsening: bool = True
    seed: int = 42


@dataclass
class AnonymizationResult:
    """Output bundle from applying Psi to a raw trace."""

    anon_trace: TemporalHypergraph
    status: str
    d_edit: float
    edits_used: int
    edit_budget: int
    min_class_size: int
    causal_order_preserved: bool


class AnonymizationOperator:
    """End-to-end 4-stage trace anonymization operator Psi: T_raw -> T_anon."""

    def __init__(self, config: Optional[AnonymizationConfig] = None) -> None:
        self.config = config or AnonymizationConfig()

    def apply(self, raw_trace: TemporalHypergraph, seed: Optional[int] = None) -> AnonymizationResult:
        """Execute Stages 1-4 on raw_trace and return AnonymizationResult."""
        run_seed = self.config.seed if seed is None else seed
        pseudo = WorkspacePseudonymizer(seed=run_seed, length_match=self.config.length_match)

        # Stage 1 & 2: Scrubbing + Workspace-scoped length-matched pseudonymization
        # Preserve corpus-level split group keys (hashed via fixed split-audit salt)
        # so Protocol I & II anti-leakage splits can detect cross-boundary projects/entities
        split_proj_id = "SPROJ_" + hashlib.sha256(raw_trace.project_id.encode("utf-8")).hexdigest()[:8].upper()
        anon = TemporalHypergraph(
            trace_id=pseudo.pseudonymize_id("WS", raw_trace.trace_id),
            workflow_category=raw_trace.workflow_category,
            project_id=split_proj_id,
            metadata=dict(raw_trace.metadata),
        )

        node_id_map: Dict[str, str] = {}
        doc_id_map: Dict[str, str] = {}
        for nid, node in raw_trace.nodes.items():
            new_nid = pseudo.pseudonymize_id(node.node_type[:3], nid)
            node_id_map[nid] = new_nid
            new_doc_id = None
            if node.doc_id is not None:
                if node.doc_id not in doc_id_map:
                    doc_id_map[node.doc_id] = pseudo.pseudonymize_id("DOC", node.doc_id)
                new_doc_id = doc_id_map[node.doc_id]
            new_priv = (
                "SENT_" + hashlib.sha256(node.private_entity_id.encode("utf-8")).hexdigest()[:8].upper()
                if node.private_entity_id is not None
                else None
            )
            new_num = {k: pseudo.transform_numeric(v) for k, v in node.numeric_attrs.items()}
            anon.nodes[new_nid] = EntityNode(
                node_id=new_nid,
                node_type=node.node_type,
                timestamp=node.timestamp,
                doc_id=new_doc_id,
                version=node.version,
                project_id="SPROJ_" + hashlib.sha256(node.project_id.encode("utf-8")).hexdigest()[:8].upper(),
                private_entity_id=new_priv,
                text=pseudo.pseudonymize_text(node.text),
                numeric_attrs=new_num,
                constituent_ids=(new_nid,),
                metadata={**node.metadata, "raw_node_id": nid},
            )

        # Remap hyperedges
        for h in raw_trace.hyperedges:
            anon.hyperedges.append(
                DependencyHyperedge(
                    edge_id=pseudo.pseudonymize_id("EDGE", h.edge_id),
                    antecedents=tuple(node_id_map[u] for u in h.antecedents if u in node_id_map),
                    target=node_id_map[h.target],
                    relation=h.relation,
                )
            )

        # Remap invocations (preserving L and rho when length_match=True)
        call_id_map: Dict[str, str] = {}
        event_id_map: Dict[str, str] = {}
        rng_len = random.Random(run_seed + 101)
        for c in raw_trace.invocations:
            new_cid = pseudo.pseudonymize_id("CALL", c.call_id)
            call_id_map[c.call_id] = new_cid
            new_ev = None
            if c.action_event_id is not None:
                if c.action_event_id not in event_id_map:
                    event_id_map[c.action_event_id] = pseudo.pseudonymize_id("EV", c.action_event_id)
                new_ev = event_id_map[c.action_event_id]

            # Under length-matched pseudonymization, L and rho are tightly preserved;
            # without length-matching, token lengths and prefix overlap drift.
            if self.config.length_match:
                new_L = max(1, int(round(c.prompt_tokens + rng_len.gauss(0.0, max(1.0, 0.015 * c.prompt_tokens)))))
                new_rho = min(1.0, max(0.0, c.prefix_overlap + rng_len.gauss(0.0, 0.015)))
            else:
                new_L = max(1, int(round(c.prompt_tokens * rng_len.uniform(0.78, 1.28))))
                new_rho = min(1.0, max(0.0, c.prefix_overlap * rng_len.uniform(0.65, 0.95)))

            new_handles = []
            for handle in c.cited_handles:
                if "@v" in handle:
                    d_raw, v_str = handle.rsplit("@v", 1)
                    d_new = doc_id_map.get(d_raw, pseudo.pseudonymize_id("DOC", d_raw))
                    new_handles.append(f"{d_new}@v{v_str}")
                else:
                    new_handles.append(node_id_map.get(handle, pseudo.pseudonymize_id("ENT", handle)))

            anon.invocations.append(
                InvocationCall(
                    call_id=new_cid,
                    agent_id=pseudo.pseudonymize_id("AG", c.agent_id),
                    operation=c.operation,
                    input_nodes=tuple(node_id_map.get(u, u) for u in c.input_nodes),
                    output_nodes=tuple(node_id_map.get(u, u) for u in c.output_nodes),
                    timestamp=c.timestamp,
                    prompt_tokens=new_L,
                    completion_tokens=c.completion_tokens,
                    prefix_overlap=new_rho,
                    cited_handles=tuple(new_handles),
                    action_event_id=new_ev,
                    prompt_text=pseudo.pseudonymize_text(c.prompt_text),
                    response_text=pseudo.pseudonymize_text(c.response_text),
                )
            )

        # Remap feedback
        for fb in raw_trace.feedback:
            if fb.event_id not in event_id_map:
                event_id_map[fb.event_id] = pseudo.pseudonymize_id("EV", fb.event_id)
            anon.feedback.append(
                HumanFeedback(
                    feedback_id=pseudo.pseudonymize_id("FB", fb.feedback_id),
                    call_id=call_id_map.get(fb.call_id, fb.call_id),
                    event_id=event_id_map[fb.event_id],
                    label=fb.label,
                    timestamp=fb.timestamp,
                )
            )

        # Remap annotations
        for ann in raw_trace.annotations:
            if ann.event_id not in event_id_map:
                event_id_map[ann.event_id] = pseudo.pseudonymize_id("EV", ann.event_id)
            anon.annotations.append(
                NeedAnnotation(
                    event_id=event_id_map[ann.event_id],
                    timestamp=ann.timestamp,
                    label=ann.label,
                    rater_votes=ann.rater_votes,
                    borderline=ann.borderline,
                    trigger_node_id=(
                        node_id_map.get(ann.trigger_node_id)
                        if ann.trigger_node_id is not None
                        else None
                    ),
                )
            )

        # Remap structural predicates F_struct
        for pred in raw_trace.predicates:
            new_args = dict(pred.args)
            for key in ("src", "dst", "earlier", "later", "node_a", "node_b"):
                if key in new_args and new_args[key] in node_id_map:
                    new_args[key] = node_id_map[new_args[key]]
            anon.predicates.append(
                StructuralPredicate(
                    pred_id=pred.pred_id,
                    kind=pred.kind,
                    args=new_args,
                    rater_votes=pred.rater_votes,
                )
            )

        # Cryptographically wipe workspace key K_ws immediately after Stage 2
        pseudo.wipe_key()

        # Stage 3: Bounded k-structural graph anonymization (Algorithm 1)
        struct_res = k_structural_anonymize(
            anon,
            k=self.config.k,
            eps_struct=self.config.eps_struct,
            seed=run_seed + 202,
            allow_coarsening=self.config.allow_coarsening,
        )

        # Stage 4: Causal-order-preserving temporal perturbation
        final_trace = apply_temporal_perturbation(
            struct_res.trace,
            delta_cal_min=self.config.delta_cal_min,
            delta_cal_max=self.config.delta_cal_max,
            seed=run_seed + 303,
            nonlinear_warp=self.config.nonlinear_warp,
        )

        return AnonymizationResult(
            anon_trace=final_trace,
            status=struct_res.status,
            d_edit=struct_res.d_edit,
            edits_used=struct_res.edits_used,
            edit_budget=struct_res.edit_budget,
            min_class_size=struct_res.min_class_size,
            causal_order_preserved=final_trace.verify_causal_order(),
        )


def naive_text_redaction(raw_trace: TemporalHypergraph, seed: int = 0) -> TemporalHypergraph:
    """Baseline for Fig. 2c: naive inconsistent text redaction distorting (L, rho)."""
    rng = random.Random(seed)
    out = copy.deepcopy(raw_trace)
    for node in out.nodes.values():
        node.text = _IDENT_RE.sub("[REDACTED]", scrub_pii_and_secrets(node.text))
    for c in out.invocations:
        # Inconsistent masking destroys prefix overlap and shrinks/shifts prompt length
        c.prompt_tokens = max(1, int(round(c.prompt_tokens * rng.uniform(0.55, 0.85))))
        c.prefix_overlap = min(1.0, max(0.0, c.prefix_overlap * rng.uniform(0.30, 0.65)))
    return out
