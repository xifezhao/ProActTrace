"""Reproducible Synthetic Workplace Corpus Generator (Section 5.1).

Generates realistic multi-agent attributed temporal hypergraphs spanning the
four workplace workflow categories described in Section 5.1:
  1. Cross-team specification evolution
  2. Engineering issue triage
  3. Collaborative document co-editing
  4. Review and approval workflows

Because raw proprietary enterprise logs cannot be publicly distributed (Ethics
Statement & Appendix C.3), this generator produces fully deterministic,
privacy-free synthetic benchmark traces with identical structural, temporal,
version-churn, and delayed-feedback properties for artifact evaluation and
reproducible experimentation.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple

from proacttrace.hypergraph import (
    DependencyHyperedge,
    EntityNode,
    HumanFeedback,
    InvocationCall,
    NeedAnnotation,
    StructuralPredicate,
    TemporalHypergraph,
)

WORKFLOW_CATEGORIES = (
    "Cross-team specification evolution",
    "Engineering issue triage",
    "Collaborative document co-editing",
    "Review and approval workflows",
)

AGENT_ROLES = (
    "context_watcher",
    "triage_router",
    "drafting_assistant",
    "reminder_agent",
)


def _sample_rater_votes(rng: random.Random, true_label: int, num_raters: int = 3, agree_prob: float = 0.91) -> Tuple[int, ...]:
    votes = []
    for _ in range(num_raters):
        if rng.random() < agree_prob:
            votes.append(true_label)
        else:
            votes.append(1 - true_label)
    return tuple(votes)


def generate_synthetic_trace(
    trace_index: int,
    project_id: str,
    private_entity_id: str,
    workflow_category: str,
    base_time: float,
    seed: int,
    high_churn: bool = False,
) -> TemporalHypergraph:
    """Generate a single causally-valid multi-agent workplace hypergraph trace."""
    rng = random.Random(seed + trace_index * 1009)
    trace_id = f"TRACE_{trace_index:04d}"

    nodes: Dict[str, EntityNode] = {}
    hyperedges: List[DependencyHyperedge] = []
    invocations: List[InvocationCall] = []
    feedback: List[HumanFeedback] = []
    annotations: List[NeedAnnotation] = []
    predicates: List[StructuralPredicate] = []

    t = base_time
    # 1. Create organizational principals (users + agents)
    n_roles = rng.randint(3, 4)
    active_roles = list(AGENT_ROLES[:n_roles])
    user_ids = [f"USR_{trace_index:03d}_{i}" for i in range(2)]
    for uid in user_ids:
        t += rng.uniform(5.0, 15.0)
        nodes[uid] = EntityNode(
            node_id=uid,
            node_type="user",
            timestamp=t,
            project_id=project_id,
            private_entity_id=private_entity_id,
            text=f"Principal {uid} email user{trace_index}@corp.internal",
        )
    for role in active_roles:
        t += rng.uniform(2.0, 8.0)
        aid = f"AG_{role}_{trace_index:03d}"
        nodes[aid] = EntityNode(
            node_id=aid,
            node_type="agent",
            timestamp=t,
            project_id=project_id,
            private_entity_id=None,
            text=f"Agent role {role} operating on {project_id}",
        )

    # 2. Create documents with version churn and linked tickets/tasks
    n_docs = rng.randint(2, 3)
    n_versions = rng.randint(3, 4) if high_churn else rng.randint(2, 3)
    doc_version_nodes: Dict[str, List[str]] = {}
    ticket_ids: List[str] = []
    edge_idx = 0

    for d_i in range(n_docs):
        doc_id = f"DOC_{trace_index:03d}_{d_i}"
        doc_version_nodes[doc_id] = []
        base_budget = rng.uniform(200.0, 500.0)
        prev_nid = None

        for v in range(1, n_versions + 1):
            t += rng.uniform(90.0, 260.0)
            nid = f"{doc_id}@v{v}"
            # Monotonically decreasing timeout budget across revisions
            budget_val = round(base_budget - (v - 1) * rng.uniform(25.0, 60.0), 2)
            nodes[nid] = EntityNode(
                node_id=nid,
                node_type="document",
                timestamp=t,
                doc_id=doc_id,
                version=v,
                project_id=project_id,
                private_entity_id=private_entity_id if d_i == 0 else None,
                text=(
                    f"Specification {doc_id} version v{v} for {project_id} "
                    f"timeout_budget={budget_val} url=https://intranet.corp/{doc_id}/v{v}"
                ),
                numeric_attrs={"timeout_budget": budget_val, "priority_score": float(v * 10)},
            )
            doc_version_nodes[doc_id].append(nid)

            if prev_nid is not None:
                edge_idx += 1
                hyperedges.append(
                    DependencyHyperedge(
                        edge_id=f"E_{trace_index:03d}_{edge_idx}",
                        antecedents=(prev_nid,),
                        target=nid,
                        relation="version_of",
                    )
                )
            prev_nid = nid

        # Create a ticket referencing the document
        t += rng.uniform(40.0, 140.0)
        tid = f"TKT_{trace_index:03d}_{d_i}"
        ticket_ids.append(tid)
        nodes[tid] = EntityNode(
            node_id=tid,
            node_type="ticket",
            timestamp=t,
            project_id=project_id,
            private_entity_id=private_entity_id,
            text=f"Ticket {tid} tracking implementation of {doc_id} owner={user_ids[0]}",
            numeric_attrs={"severity": float(rng.randint(1, 5))},
        )
        edge_idx += 1
        ant_nodes = (doc_version_nodes[doc_id][0], doc_version_nodes[doc_id][-1])
        hyperedges.append(
            DependencyHyperedge(
                edge_id=f"E_{trace_index:03d}_{edge_idx}",
                antecedents=ant_nodes,
                target=tid,
                relation="references",
            )
        )

    # Create downstream synthesized task node (multi-antecedent hyperedge)
    t += rng.uniform(80.0, 180.0)
    task_id = f"TSK_{trace_index:03d}_0"
    nodes[task_id] = EntityNode(
        node_id=task_id,
        node_type="task",
        timestamp=t,
        project_id=project_id,
        private_entity_id=private_entity_id,
        text=f"Release checklist {task_id} synthesizing {', '.join(ticket_ids)}",
    )
    edge_idx += 1
    hyperedges.append(
        DependencyHyperedge(
            edge_id=f"E_{trace_index:03d}_{edge_idx}",
            antecedents=tuple(ticket_ids),
            target=task_id,
            relation="derived_from",
        )
    )

    # 3. Structural predicates F_struct (reachability, version_precedence, numeric_order)
    first_doc = f"DOC_{trace_index:03d}_0"
    v_list = doc_version_nodes[first_doc]
    predicates.append(
        StructuralPredicate(
            pred_id=f"P_{trace_index:03d}_reach",
            kind="reachability",
            args={"src": v_list[0], "dst": task_id},
            rater_votes=_sample_rater_votes(rng, 1, agree_prob=0.94),
        )
    )
    if len(v_list) >= 2:
        predicates.append(
            StructuralPredicate(
                pred_id=f"P_{trace_index:03d}_ver",
                kind="version_precedence",
                args={"earlier": v_list[0], "later": v_list[-1]},
                rater_votes=_sample_rater_votes(rng, 1, agree_prob=0.96),
            )
        )
        predicates.append(
            StructuralPredicate(
                pred_id=f"P_{trace_index:03d}_num",
                kind="numeric_order",
                args={"node_a": v_list[-1], "node_b": v_list[0], "attr": "timeout_budget", "op": "<"},
                rater_votes=_sample_rater_votes(rng, 1, agree_prob=0.93),
            )
        )

    # 4. Blind-annotated Need(e) checkpoints (positive and negative/silence checkpoints)
    n_events = rng.randint(4, 6)
    all_doc_nodes = [nid for vs in doc_version_nodes.values() for nid in vs]
    ev_times = sorted(
        nodes[nid].timestamp for nid in all_doc_nodes[1:]
    )
    if not ev_times:
        ev_times = [base_time + 200.0]

    dismiss_events_added = 0
    for e_idx in range(n_events):
        ev_id = f"EV_{trace_index:03d}_{e_idx}"
        if e_idx < len(ev_times):
            ev_t = ev_times[e_idx] + 5.0
            trig_nid = all_doc_nodes[min(e_idx + 1, len(all_doc_nodes) - 1)]
            true_need = 1
        else:
            ev_t = t + (e_idx - len(ev_times) + 1) * rng.uniform(120.0, 260.0)
            trig_nid = ticket_ids[0]
            true_need = 1 if rng.random() < 0.45 else 0

        votes = _sample_rater_votes(rng, true_need, num_raters=3, agree_prob=0.90)
        maj = 1 if sum(votes) >= 2 else 0
        annotations.append(
            NeedAnnotation(
                event_id=ev_id,
                timestamp=ev_t,
                label=maj,
                rater_votes=votes,
                borderline=(len(set(votes)) > 1),
                trigger_node_id=trig_nid,
            )
        )

    # 5. Historical multi-agent invocation stream U & delayed human feedback F
    t_horizon = max(t, max(a.timestamp for a in annotations)) + 450.0
    n_calls = rng.randint(10, 16)
    base_prompt_len = rng.randint(900, 2800)
    call_start = base_time + 120.0
    step_dt = (t_horizon - call_start - 360.0) / max(n_calls, 1)

    for c_i in range(n_calls):
        ct = call_start + c_i * step_dt + rng.uniform(1.0, 15.0)
        role = active_roles[c_i % len(active_roles)]
        prompt_L = int(base_prompt_len + c_i * rng.randint(80, 220))
        rho = round(min(0.96, max(0.35, 0.55 + 0.03 * c_i + rng.uniform(-0.05, 0.05))), 4)
        cited_doc = all_doc_nodes[min(c_i % len(all_doc_nodes), len(all_doc_nodes) - 1)]
        ev_ref = annotations[c_i % len(annotations)].event_id if c_i % 3 == 0 else None
        call_id = f"CALL_{trace_index:03d}_{c_i:02d}"
        invocations.append(
            InvocationCall(
                call_id=call_id,
                agent_id=role,
                operation="act" if ev_ref is not None else "read_context",
                input_nodes=(cited_doc, ticket_ids[0]),
                output_nodes=(task_id,),
                timestamp=ct,
                prompt_tokens=prompt_L,
                completion_tokens=rng.randint(60, 240),
                prefix_overlap=rho,
                cited_handles=(cited_doc,),
                action_event_id=ev_ref,
                prompt_text=f"Role {role} inspecting {cited_doc} for {project_id}",
                response_text=f"Checked {cited_doc} for ticket {ticket_ids[0]}",
            )
        )
        # Sparse delayed human feedback (heavy-tailed delay)
        if ev_ref is not None and rng.random() < 0.65:
            delay = rng.uniform(60.0, 900.0)
            fb_label = "dismiss" if (dismiss_events_added < 2 and rng.random() < 0.45) else rng.choice(["accept", "edit"])
            if fb_label == "dismiss":
                dismiss_events_added += 1
            feedback.append(
                HumanFeedback(
                    feedback_id=f"FB_{trace_index:03d}_{c_i:02d}",
                    call_id=call_id,
                    event_id=ev_ref,
                    label=fb_label,
                    timestamp=ct + delay,
                )
            )

    # Ensure at least one dismissal event per trace for Clause 4 testing
    if dismiss_events_added == 0 and invocations:
        c0 = invocations[0]
        ev0 = annotations[0].event_id
        feedback.append(
            HumanFeedback(
                feedback_id=f"FB_{trace_index:03d}_dismiss",
                call_id=c0.call_id,
                event_id=ev0,
                label="dismiss",
                timestamp=c0.timestamp + 150.0,
            )
        )

    # Terminal dummy event node to guarantee clean tail margin
    final_t = max(
        t_horizon,
        max((f.timestamp for f in feedback), default=t_horizon) + 420.0,
    )
    end_nid = f"TSK_{trace_index:03d}_end"
    nodes[end_nid] = EntityNode(
        node_id=end_nid,
        node_type="task",
        timestamp=final_t,
        project_id=project_id,
        private_entity_id=None,
        text=f"Episode close marker for {project_id}",
    )

    return TemporalHypergraph(
        trace_id=trace_id,
        workflow_category=workflow_category,
        project_id=project_id,
        nodes=nodes,
        hyperedges=hyperedges,
        invocations=invocations,
        feedback=feedback,
        annotations=annotations,
        predicates=predicates,
        metadata={
            "high_churn": high_churn,
            "num_roles": n_roles,
            "synthetic": True,
        },
    )


def generate_synthetic_corpus(
    num_traces: int = 40,
    num_projects: int = 10,
    seed: int = 2026,
) -> List[TemporalHypergraph]:
    """Generate a chronologically-ordered synthetic corpus of multi-agent workplace traces.

    Some projects intentionally span the chronological train/test midpoint so that
    Protocol I's Test-All vs. Test-Scored filtering and RQ3's leakage inflation
    are faithfully exercised, while Protocol II partitions connected project-entity
    components cleanly with zero overlap.
    """
    traces: List[TemporalHypergraph] = []
    # Distribute traces across weeks in non-overlapping chronological blocks
    t_cursor = 1_700_000_000.0
    for idx in range(num_traces):
        cat = WORKFLOW_CATEGORIES[idx % len(WORKFLOW_CATEGORIES)]
        # First 3 projects span across the midpoint (cross-boundary projects for Protocol I);
        # remaining projects are strictly localized to either early or late windows.
        if idx % 4 == 0:
            proj_idx = idx % 3
        elif idx < int(num_traces * 0.65):
            proj_idx = 3 + (idx % max(1, (num_projects - 3) // 2))
        else:
            half = max(1, (num_projects - 3) // 2)
            proj_idx = 3 + half + (idx % max(1, num_projects - 3 - half))

        project_id = f"PROJ_{proj_idx:02d}"
        private_entity_id = f"ENT_PRIV_{proj_idx:02d}"
        high_churn = (idx % 2 == 1)

        tr = generate_synthetic_trace(
            trace_index=idx,
            project_id=project_id,
            private_entity_id=private_entity_id,
            workflow_category=cat,
            base_time=t_cursor,
            seed=seed,
            high_churn=high_churn,
        )
        traces.append(tr)
        # Advance cursor by > delta_cal_max (15 days) so workspace-level calendar shifts
        # never reorder traces across the Protocol I chronological cutoff
        t_cursor = tr.time_bounds()[1] + 15 * 86400.0

    return traces
