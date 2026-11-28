"""Deterministic Snapshot-Branching Sandbox M_sb (Section 4.1).

Formalizes the stateful workplace tool environment as:
    M_sb = (W, w_0, --tool-->, snap, restore)
with exact snapshot round-trip identity: restore(snap(w_t)) == w_t.
Supports fair counterfactual policy forking from identical world states w_t
and counterfactual re-execution under upstream version mutations.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from proacttrace.hypergraph import EntityNode, TemporalHypergraph


@dataclass(frozen=True)
class ExogenousEvent:
    """Scheduled exogenous event from T_anon (document edit, ticket, message, dismissal)."""

    timestamp: float
    event_kind: str  # "mutate", "need", "dismiss", "artifact"
    payload: Dict[str, Any]


@dataclass
class WorldState:
    """Encapsulates the four components of world state w_t in W (Section 4.1):
      (i)   versioned_store: accessible documents, tickets, and tasks (V'_ent)
      (ii)  virtual_clock: current virtual timestamp t
      (iii) event_cursor: cursor into the scheduled exogenous event stream
      (iv)  interaction_history: cumulative structured tool/action/citation log
    """

    versioned_store: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    latest_doc_versions: Dict[str, int] = field(default_factory=dict)
    virtual_clock: float = 0.0
    event_cursor: int = 0
    interaction_history: List[Dict[str, Any]] = field(default_factory=list)
    active_needs: Dict[str, float] = field(default_factory=dict)
    dismissed_events: Dict[str, float] = field(default_factory=dict)
    agent_last_act: Dict[str, float] = field(default_factory=dict)

    def canonical_json(self) -> str:
        """Deterministic canonical serialization for equality and hashing."""
        return json.dumps(
            {
                "versioned_store": self.versioned_store,
                "latest_doc_versions": self.latest_doc_versions,
                "virtual_clock": self.virtual_clock,
                "event_cursor": self.event_cursor,
                "interaction_history": self.interaction_history,
                "active_needs": self.active_needs,
                "dismissed_events": self.dismissed_events,
                "agent_last_act": self.agent_last_act,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    def state_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SandboxSnapshot:
    """Immutable snapshot handle in I_snap (Section 4.1)."""

    snapshot_id: str
    serialized_state: str


class BranchingSandbox:
    """Deterministic snapshot-branching sandbox M_sb (Eq. 7)."""

    def __init__(self, trace: TemporalHypergraph) -> None:
        self.trace = trace
        self._events: List[ExogenousEvent] = self._build_exogenous_stream(trace)
        self._snapshots: Dict[str, SandboxSnapshot] = {}
        self._state: WorldState = self._build_initial_state(trace)
        self._t_start, self._t_end = trace.time_bounds()

    @staticmethod
    def _build_initial_state(trace: TemporalHypergraph) -> WorldState:
        t_start, _ = trace.time_bounds()
        return WorldState(virtual_clock=t_start, event_cursor=0)

    @staticmethod
    def _build_exogenous_stream(trace: TemporalHypergraph) -> List[ExogenousEvent]:
        """Build strictly timestamp-ordered exogenous event stream from T_anon."""
        events: List[ExogenousEvent] = []

        # Document mutations from version_of edges
        mut_targets: Dict[str, Tuple[str, int, int]] = {}
        for u, v, rel in trace.induced_pairwise_edges():
            if rel == "version_of" and u in trace.nodes and v in trace.nodes:
                nu, nv = trace.nodes[u], trace.nodes[v]
                if nu.doc_id is not None and nv.doc_id == nu.doc_id and nu.version is not None and nv.version is not None:
                    mut_targets[v] = (nv.doc_id, nu.version, nv.version)

        for nid, node in sorted(trace.nodes.items(), key=lambda kv: (kv[1].timestamp, kv[0])):
            if nid in mut_targets:
                doc_id, v_old, v_new = mut_targets[nid]
                events.append(
                    ExogenousEvent(
                        timestamp=node.timestamp,
                        event_kind="mutate",
                        payload={
                            "node_id": nid,
                            "doc_id": doc_id,
                            "v_old": v_old,
                            "v_new": v_new,
                            "text": node.text,
                            "numeric_attrs": dict(node.numeric_attrs),
                            "project_id": node.project_id,
                            "private_entity_id": node.private_entity_id,
                        },
                    )
                )
            else:
                events.append(
                    ExogenousEvent(
                        timestamp=node.timestamp,
                        event_kind="artifact",
                        payload={
                            "node_id": nid,
                            "node_type": node.node_type,
                            "doc_id": node.doc_id,
                            "version": node.version,
                            "text": node.text,
                            "numeric_attrs": dict(node.numeric_attrs),
                            "project_id": node.project_id,
                            "private_entity_id": node.private_entity_id,
                        },
                    )
                )

        for ann in trace.annotations:
            if ann.label == 1:
                events.append(
                    ExogenousEvent(
                        timestamp=ann.timestamp,
                        event_kind="need",
                        payload={
                            "event_id": ann.event_id,
                            "trigger_node_id": ann.trigger_node_id,
                            "borderline": ann.borderline,
                        },
                    )
                )

        for fb in trace.feedback:
            if fb.label == "dismiss":
                events.append(
                    ExogenousEvent(
                        timestamp=fb.timestamp,
                        event_kind="dismiss",
                        payload={
                            "event_id": fb.event_id,
                            "feedback_id": fb.feedback_id,
                            "call_id": fb.call_id,
                        },
                    )
                )

        # Stable deterministic ordering by (timestamp, priority)
        kind_order = {"artifact": 0, "mutate": 1, "need": 2, "dismiss": 3}
        events.sort(key=lambda e: (e.timestamp, kind_order.get(e.event_kind, 9)))
        return events

    @property
    def state(self) -> WorldState:
        return self._state

    @property
    def exogenous_events(self) -> Sequence[ExogenousEvent]:
        return self._events

    @property
    def t_end(self) -> float:
        return self._t_end

    def snap(self, label: Optional[str] = None) -> SandboxSnapshot:
        """Serialize current world state w_t into an immutable snapshot handle."""
        serialized = self._state.canonical_json()
        sid = label or f"snap_{len(self._snapshots)}_{self._state.state_hash()[:10]}"
        handle = SandboxSnapshot(snapshot_id=sid, serialized_state=serialized)
        self._snapshots[sid] = handle
        return handle

    def restore(self, snapshot: SandboxSnapshot) -> WorldState:
        """Recover exact world state w_t satisfying restore(snap(w_t)) == w_t."""
        data = json.loads(snapshot.serialized_state)
        self._state = WorldState(
            versioned_store=data["versioned_store"],
            latest_doc_versions={k: int(v) for k, v in data["latest_doc_versions"].items()},
            virtual_clock=float(data["virtual_clock"]),
            event_cursor=int(data["event_cursor"]),
            interaction_history=list(data["interaction_history"]),
            active_needs={k: float(v) for k, v in data["active_needs"].items()},
            dismissed_events={k: float(v) for k, v in data["dismissed_events"].items()},
            agent_last_act={k: float(v) for k, v in data["agent_last_act"].items()},
        )
        return self._state

    def advance_to(self, target_time: float) -> List[ExogenousEvent]:
        """Advance virtual clock to target_time, injecting scheduled exogenous events in order."""
        injected: List[ExogenousEvent] = []
        while self._state.event_cursor < len(self._events):
            ev = self._events[self._state.event_cursor]
            if ev.timestamp > target_time:
                break
            self._apply_exogenous(ev)
            injected.append(ev)
            self._state.event_cursor += 1
        if target_time > self._state.virtual_clock:
            self._state.virtual_clock = target_time
        return injected

    def step_next_exogenous(self) -> Optional[ExogenousEvent]:
        """Advance to and inject the next single exogenous event."""
        if self._state.event_cursor >= len(self._events):
            return None
        ev = self._events[self._state.event_cursor]
        self._state.virtual_clock = max(self._state.virtual_clock, ev.timestamp)
        self._apply_exogenous(ev)
        self._state.event_cursor += 1
        return ev

    def _apply_exogenous(self, ev: ExogenousEvent) -> None:
        if ev.event_kind == "artifact":
            p = ev.payload
            self._state.versioned_store[p["node_id"]] = {
                "node_id": p["node_id"],
                "node_type": p["node_type"],
                "doc_id": p["doc_id"],
                "version": p["version"],
                "timestamp": ev.timestamp,
                "text": p["text"],
                "numeric_attrs": dict(p["numeric_attrs"]),
                "project_id": p["project_id"],
                "private_entity_id": p["private_entity_id"],
            }
            if p["doc_id"] is not None and p["version"] is not None:
                prev_v = self._state.latest_doc_versions.get(p["doc_id"], -1)
                if p["version"] > prev_v:
                    self._state.latest_doc_versions[p["doc_id"]] = int(p["version"])
        elif ev.event_kind == "mutate":
            p = ev.payload
            self._state.versioned_store[p["node_id"]] = {
                "node_id": p["node_id"],
                "node_type": "document",
                "doc_id": p["doc_id"],
                "version": p["v_new"],
                "timestamp": ev.timestamp,
                "text": p["text"],
                "numeric_attrs": dict(p["numeric_attrs"]),
                "project_id": p["project_id"],
                "private_entity_id": p["private_entity_id"],
            }
            self._state.latest_doc_versions[p["doc_id"]] = int(p["v_new"])
            self._state.interaction_history.append(
                {
                    "timestamp": ev.timestamp,
                    "kind": "mutate",
                    "doc_id": p["doc_id"],
                    "v_old": p["v_old"],
                    "v_new": p["v_new"],
                }
            )
        elif ev.event_kind == "need":
            eid = ev.payload["event_id"]
            self._state.active_needs[eid] = ev.timestamp
            self._state.interaction_history.append(
                {
                    "timestamp": ev.timestamp,
                    "kind": "need",
                    "event_id": eid,
                    "trigger_node_id": ev.payload.get("trigger_node_id"),
                }
            )
        elif ev.event_kind == "dismiss":
            eid = ev.payload["event_id"]
            self._state.dismissed_events[eid] = ev.timestamp
            self._state.interaction_history.append(
                {
                    "timestamp": ev.timestamp,
                    "kind": "dismiss",
                    "event_id": eid,
                }
            )

    def execute_tool(
        self,
        agent_id: str,
        operation: str,
        cited_handles: Sequence[str] = (),
        action_event_id: Optional[str] = None,
        response_text: str = "",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        latency: float = 0.0,
        implicit_stale_docs: Sequence[Tuple[str, int]] = (),
    ) -> Dict[str, Any]:
        """Deterministic transition --tool--> recording agent action and citations."""
        if latency > 0.0:
            self.advance_to(self._state.virtual_clock + latency)
        ts = self._state.virtual_clock
        record = {
            "timestamp": ts,
            "kind": "agent_step",
            "agent_id": agent_id,
            "operation": operation,
            "cited_handles": list(cited_handles),
            "action_event_id": action_event_id,
            "response_text": response_text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "implicit_stale_docs": [list(x) for x in implicit_stale_docs],
        }
        self._state.interaction_history.append(record)
        if operation == "act" and action_event_id is not None:
            self._state.agent_last_act[action_event_id] = ts
        return record

    def fork_and_run(
        self,
        snapshot: SandboxSnapshot,
        policy_fn: Callable[["BranchingSandbox"], Any],
    ) -> Tuple[Any, List[Dict[str, Any]]]:
        """Restore snapshot w_t, execute policy_fn deterministically, return (result, history)."""
        self.restore(snapshot)
        result = policy_fn(self)
        return result, copy.deepcopy(self._state.interaction_history)

    def counterfactual_inject_mutation(
        self,
        snapshot: SandboxSnapshot,
        doc_id: str,
        v_old: int,
        v_new: int,
        new_text: str,
        policy_fn: Callable[["BranchingSandbox"], Any],
    ) -> Tuple[Any, List[Dict[str, Any]]]:
        """Counterfactual re-execution (Section 4.1): restore w_t, inject upstream
        revision v_old -> v_new, and replay downstream agent steps."""
        self.restore(snapshot)
        ts = self._state.virtual_clock + 1e-3
        self._state.virtual_clock = ts
        self._apply_exogenous(
            ExogenousEvent(
                timestamp=ts,
                event_kind="mutate",
                payload={
                    "node_id": f"{doc_id}@v{v_new}",
                    "doc_id": doc_id,
                    "v_old": v_old,
                    "v_new": v_new,
                    "text": new_text,
                    "numeric_attrs": {},
                    "project_id": self.trace.project_id,
                    "private_entity_id": None,
                },
            )
        )
        result = policy_fn(self)
        return result, copy.deepcopy(self._state.interaction_history)
