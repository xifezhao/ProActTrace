"""Attributed Temporal Hypergraph formulation (Section 3.1).

Models an observable multi-agent workplace trace as the five-tuple:
    T = (V_ent, E_dep, U, t, F)
paired with blind-annotated proactive-need checkpoints and structural
task predicates F_struct.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

VALID_NODE_TYPES = frozenset({"document", "ticket", "task", "user", "agent", "group"})
VALID_RELATIONS = frozenset({"version_of", "derived_from", "references", "triggers"})
VALID_FEEDBACK = frozenset({"accept", "edit", "dismiss"})
VALID_PREDICATE_KINDS = frozenset({"reachability", "version_precedence", "numeric_order"})


@dataclass
class EntityNode:
    """Typed entity or artifact node v in V_ent (Section 3.1)."""

    node_id: str
    node_type: str  # document, ticket, task, user, agent, group
    timestamp: float
    doc_id: Optional[str] = None
    version: Optional[int] = None
    project_id: str = "PROJ_0"
    private_entity_id: Optional[str] = None
    text: str = ""
    numeric_attrs: Dict[str, float] = field(default_factory=dict)
    constituent_ids: Tuple[str, ...] = field(default_factory=tuple)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.node_type not in VALID_NODE_TYPES:
            raise ValueError(f"Invalid node_type={self.node_type!r}; expected one of {VALID_NODE_TYPES}")
        if not self.constituent_ids:
            self.constituent_ids = (self.node_id,)

    @property
    def handle(self) -> str:
        """Canonical versioned citation handle [doc_id@vN] if document, else node_id."""
        if self.doc_id is not None and self.version is not None:
            return f"{self.doc_id}@v{self.version}"
        return self.node_id

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type,
            "timestamp": self.timestamp,
            "doc_id": self.doc_id,
            "version": self.version,
            "project_id": self.project_id,
            "private_entity_id": self.private_entity_id,
            "text": self.text,
            "numeric_attrs": dict(self.numeric_attrs),
            "constituent_ids": list(self.constituent_ids),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EntityNode":
        return cls(
            node_id=data["node_id"],
            node_type=data["node_type"],
            timestamp=float(data["timestamp"]),
            doc_id=data.get("doc_id"),
            version=data.get("version"),
            project_id=data.get("project_id", "PROJ_0"),
            private_entity_id=data.get("private_entity_id"),
            text=data.get("text", ""),
            numeric_attrs={k: float(v) for k, v in data.get("numeric_attrs", {}).items()},
            constituent_ids=tuple(data.get("constituent_ids", (data["node_id"],))),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class DependencyHyperedge:
    """Directed dependency hyperedge r = (U_r, v_r, rel_r) in E_dep (Section 3.1)."""

    edge_id: str
    antecedents: Tuple[str, ...]
    target: str
    relation: str

    def __post_init__(self) -> None:
        if not self.antecedents:
            raise ValueError("Hyperedge antecedent set U_r must be non-empty.")
        if self.relation not in VALID_RELATIONS:
            raise ValueError(f"Invalid relation={self.relation!r}; expected one of {VALID_RELATIONS}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "antecedents": list(self.antecedents),
            "target": self.target,
            "relation": self.relation,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DependencyHyperedge":
        return cls(
            edge_id=data["edge_id"],
            antecedents=tuple(data["antecedents"]),
            target=data["target"],
            relation=data["relation"],
        )


@dataclass
class InvocationCall:
    """Multi-agent/tool invocation record c_i in U (Section 3.1)."""

    call_id: str
    agent_id: str
    operation: str
    input_nodes: Tuple[str, ...]
    output_nodes: Tuple[str, ...]
    timestamp: float
    prompt_tokens: int
    completion_tokens: int = 0
    prefix_overlap: float = 0.0
    cited_handles: Tuple[str, ...] = field(default_factory=tuple)
    action_event_id: Optional[str] = None
    prompt_text: str = ""
    response_text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "call_id": self.call_id,
            "agent_id": self.agent_id,
            "operation": self.operation,
            "input_nodes": list(self.input_nodes),
            "output_nodes": list(self.output_nodes),
            "timestamp": self.timestamp,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "prefix_overlap": self.prefix_overlap,
            "cited_handles": list(self.cited_handles),
            "action_event_id": self.action_event_id,
            "prompt_text": self.prompt_text,
            "response_text": self.response_text,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InvocationCall":
        return cls(
            call_id=data["call_id"],
            agent_id=data["agent_id"],
            operation=data["operation"],
            input_nodes=tuple(data.get("input_nodes", ())),
            output_nodes=tuple(data.get("output_nodes", ())),
            timestamp=float(data["timestamp"]),
            prompt_tokens=int(data["prompt_tokens"]),
            completion_tokens=int(data.get("completion_tokens", 0)),
            prefix_overlap=float(data.get("prefix_overlap", 0.0)),
            cited_handles=tuple(data.get("cited_handles", ())),
            action_event_id=data.get("action_event_id"),
            prompt_text=data.get("prompt_text", ""),
            response_text=data.get("response_text", ""),
        )


@dataclass
class HumanFeedback:
    """Delayed human feedback f = (c_i, y_f, t_f) in F (Section 3.1)."""

    feedback_id: str
    call_id: str
    event_id: str
    label: str  # accept, edit, dismiss
    timestamp: float

    def __post_init__(self) -> None:
        if self.label not in VALID_FEEDBACK:
            raise ValueError(f"Invalid feedback label={self.label!r}; expected one of {VALID_FEEDBACK}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feedback_id": self.feedback_id,
            "call_id": self.call_id,
            "event_id": self.event_id,
            "label": self.label,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HumanFeedback":
        return cls(
            feedback_id=data["feedback_id"],
            call_id=data["call_id"],
            event_id=data["event_id"],
            label=data["label"],
            timestamp=float(data["timestamp"]),
        )


@dataclass
class NeedAnnotation:
    """Blind multi-annotator ground-truth Need(e) checkpoint (Section 5.2)."""

    event_id: str
    timestamp: float
    label: int  # 0 or 1
    rater_votes: Tuple[int, ...] = field(default_factory=tuple)
    borderline: bool = False
    trigger_node_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "label": self.label,
            "rater_votes": list(self.rater_votes),
            "borderline": self.borderline,
            "trigger_node_id": self.trigger_node_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NeedAnnotation":
        return cls(
            event_id=data["event_id"],
            timestamp=float(data["timestamp"]),
            label=int(data["label"]),
            rater_votes=tuple(int(x) for x in data.get("rater_votes", ())),
            borderline=bool(data.get("borderline", False)),
            trigger_node_id=data.get("trigger_node_id"),
        )


@dataclass
class StructuralPredicate:
    """Structural or order-preserving task predicate phi_goal in F_struct (Section 3.3).

    Supported predicate kinds:
      - 'reachability': args={'src': u, 'dst': v} -> directed path from u to v in E_bar_dep.
      - 'version_precedence': args={'earlier': u, 'later': v} -> version_of path or t(u) < t(v) on same doc.
      - 'numeric_order': args={'node_a': u, 'node_b': v, 'attr': key, 'op': '<' | '<=' | '>' | '>='}.
    """

    pred_id: str
    kind: str
    args: Dict[str, Any]
    rater_votes: Tuple[int, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.kind not in VALID_PREDICATE_KINDS:
            raise ValueError(f"Invalid predicate kind={self.kind!r}; expected one of {VALID_PREDICATE_KINDS}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pred_id": self.pred_id,
            "kind": self.kind,
            "args": dict(self.args),
            "rater_votes": list(self.rater_votes),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StructuralPredicate":
        return cls(
            pred_id=data["pred_id"],
            kind=data["kind"],
            args=dict(data["args"]),
            rater_votes=tuple(int(x) for x in data.get("rater_votes", ())),
        )


@dataclass
class TemporalHypergraph:
    """Observable multi-agent workplace trace T = (V_ent, E_dep, U, t, F) (Eq. 1)."""

    trace_id: str
    workflow_category: str
    project_id: str
    nodes: Dict[str, EntityNode] = field(default_factory=dict)
    hyperedges: List[DependencyHyperedge] = field(default_factory=list)
    invocations: List[InvocationCall] = field(default_factory=list)
    feedback: List[HumanFeedback] = field(default_factory=list)
    annotations: List[NeedAnnotation] = field(default_factory=list)
    predicates: List[StructuralPredicate] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def induced_pairwise_edges(self) -> List[Tuple[str, str, str]]:
        """Return E_bar_dep = {(u, v_r, rel_r) | (U_r, v_r, rel_r) in E_dep, u in U_r}."""
        edges: List[Tuple[str, str, str]] = []
        seen: Set[Tuple[str, str, str]] = set()
        for h in self.hyperedges:
            for u in h.antecedents:
                key = (u, h.target, h.relation)
                if key not in seen:
                    seen.add(key)
                    edges.append(key)
        return edges

    def induced_pairwise_set(self) -> Set[Tuple[str, str]]:
        """Return unlabeled pairwise precedence pairs {(u, v)}."""
        return {(u, v) for u, v, _ in self.induced_pairwise_edges()}

    def min_causal_gap(self) -> float:
        """Compute min_{(u,v) in E_bar_dep} (t(v) - t(u))."""
        gaps = [
            self.nodes[v].timestamp - self.nodes[u].timestamp
            for u, v, _ in self.induced_pairwise_edges()
            if u in self.nodes and v in self.nodes
        ]
        return min(gaps) if gaps else float("inf")

    def verify_causal_order(self) -> bool:
        """Verify t(u) < t(v) for every (u, v) in E_bar_dep and t_f > t(c_i) for feedback."""
        for u, v, _ in self.induced_pairwise_edges():
            if u not in self.nodes or v not in self.nodes:
                return False
            if not (self.nodes[u].timestamp < self.nodes[v].timestamp):
                return False
        call_times = {c.call_id: c.timestamp for c in self.invocations}
        for fb in self.feedback:
            if fb.call_id in call_times and not (fb.timestamp > call_times[fb.call_id]):
                return False
        return True

    def time_bounds(self) -> Tuple[float, float]:
        """Return (min_timestamp, max_timestamp) across all trace events."""
        times: List[float] = [n.timestamp for n in self.nodes.values()]
        times.extend(c.timestamp for c in self.invocations)
        times.extend(f.timestamp for f in self.feedback)
        times.extend(a.timestamp for a in self.annotations)
        if not times:
            return (0.0, 0.0)
        return (min(times), max(times))

    def private_entity_ids(self) -> Set[str]:
        """Return set of all private_entity_id values present in this trace."""
        return {
            n.private_entity_id
            for n in self.nodes.values()
            if n.private_entity_id is not None
        }

    def project_ids(self) -> Set[str]:
        """Return set of all project IDs referenced in this trace."""
        projs = {self.project_id}
        projs.update(n.project_id for n in self.nodes.values() if n.project_id)
        return projs

    def document_mutations(self) -> List[Tuple[float, str, int, int]]:
        """Extract sorted document mutation events (t, doc_id, v_old, v_new)."""
        muts: List[Tuple[float, str, int, int]] = []
        for u, v, rel in self.induced_pairwise_edges():
            if rel == "version_of" and u in self.nodes and v in self.nodes:
                nu, nv = self.nodes[u], self.nodes[v]
                if nu.doc_id is not None and nv.doc_id == nu.doc_id and nu.version is not None and nv.version is not None:
                    muts.append((nv.timestamp, nv.doc_id, nu.version, nv.version))
        muts.sort(key=lambda x: x[0])
        return muts

    def evaluate_predicate(self, pred: StructuralPredicate) -> bool:
        """Evaluate whether this hypergraph satisfies structural predicate phi_goal in F_struct."""
        if pred.kind == "reachability":
            src = pred.args["src"]
            dst = pred.args["dst"]
            if src not in self.nodes or dst not in self.nodes:
                return False
            adj: Dict[str, List[str]] = defaultdict(list)
            for u, v, _ in self.induced_pairwise_edges():
                adj[u].append(v)
            visited: Set[str] = {src}
            queue: deque[str] = deque([src])
            while queue:
                curr = queue.popleft()
                if curr == dst:
                    return True
                for nxt in adj.get(curr, ()):
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)
            return False

        if pred.kind == "version_precedence":
            earlier = pred.args["earlier"]
            later = pred.args["later"]
            if earlier not in self.nodes or later not in self.nodes:
                return False
            nu, nv = self.nodes[earlier], self.nodes[later]
            if nu.doc_id != nv.doc_id:
                return False
            return nu.timestamp < nv.timestamp

        if pred.kind == "numeric_order":
            na = pred.args["node_a"]
            nb = pred.args["node_b"]
            attr = pred.args["attr"]
            op = pred.args.get("op", "<")
            if na not in self.nodes or nb not in self.nodes:
                return False
            va = self.nodes[na].numeric_attrs.get(attr)
            vb = self.nodes[nb].numeric_attrs.get(attr)
            if va is None or vb is None:
                return False
            if op == "<":
                return va < vb
            if op == "<=":
                return va <= vb
            if op == ">":
                return va > vb
            if op == ">=":
                return va >= vb
            raise ValueError(f"Unsupported numeric_order op={op!r}")

        raise ValueError(f"Unknown predicate kind={pred.kind!r}")

    def workload_pairs(self) -> List[Tuple[float, float]]:
        """Return empirical (L, rho) pairs across invocations U."""
        return [(float(c.prompt_tokens), float(c.prefix_overlap)) for c in self.invocations]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "workflow_category": self.workflow_category,
            "project_id": self.project_id,
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "hyperedges": [e.to_dict() for e in self.hyperedges],
            "invocations": [c.to_dict() for c in self.invocations],
            "feedback": [f.to_dict() for f in self.feedback],
            "annotations": [a.to_dict() for a in self.annotations],
            "predicates": [p.to_dict() for p in self.predicates],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TemporalHypergraph":
        return cls(
            trace_id=data["trace_id"],
            workflow_category=data["workflow_category"],
            project_id=data["project_id"],
            nodes={nid: EntityNode.from_dict(nd) for nid, nd in data.get("nodes", {}).items()},
            hyperedges=[DependencyHyperedge.from_dict(e) for e in data.get("hyperedges", [])],
            invocations=[InvocationCall.from_dict(c) for c in data.get("invocations", [])],
            feedback=[HumanFeedback.from_dict(f) for f in data.get("feedback", [])],
            annotations=[NeedAnnotation.from_dict(a) for a in data.get("annotations", [])],
            predicates=[StructuralPredicate.from_dict(p) for p in data.get("predicates", [])],
            metadata=dict(data.get("metadata", {})),
        )
