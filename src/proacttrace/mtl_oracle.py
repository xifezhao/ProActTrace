"""Executable Finite-Trace Metric Temporal Logic (MTL_f) Monitors (Sec. 4.2 & App. A).

Implements:
  - Unified truncated evaluation window [0, T_end - Delta_tail] with
    Delta_tail = max(Delta_SLA, Delta_sync)
  - Version Freshness specification Phi_fresh (Eq. 8)
  - Conflict-Free Proactivity & Silence specification Phi_proact (Eq. 9, Clauses 1-4)
  - Optional Signal Temporal Logic (STL) quantitative robustness margins
  - Constructive zero-delay witness schedule pi_imm (Proposition 1, App. A.2)
  - Linear-time O(N_tau) sliding-window trace scanning per entity/event
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


@dataclass(frozen=True)
class MTLParameters:
    """Fixed temporal specification parameters (Table 5 / Section 4.2)."""

    delta_sync: float = 120.0   # Synchronization grace window (seconds)
    delta_sla: float = 300.0    # Proactive response SLA window (seconds)
    delta_look: float = 360.0   # Lookback justification window (>= delta_sla)
    delta_cool: float = 600.0   # Cooldown anti-duplication window (> 0)
    delta_mute: float = 1800.0  # Post-dismissal silence window (>= 0)

    def __post_init__(self) -> None:
        if self.delta_sync < 0 or self.delta_sla < 0 or self.delta_mute < 0:
            raise ValueError("Temporal windows delta_sync, delta_sla, delta_mute must be >= 0.")
        if self.delta_cool <= 0:
            raise ValueError("Cooldown window delta_cool must be > 0 (Proposition 1).")
        if self.delta_look < self.delta_sla:
            raise ValueError(
                f"Window consistency violated: delta_look ({self.delta_look}) < delta_sla ({self.delta_sla})."
            )

    @property
    def delta_tail(self) -> float:
        """Unified truncated tail margin Delta_tail = max(Delta_SLA, Delta_sync)."""
        return max(self.delta_sla, self.delta_sync)


@dataclass
class MTLTraceEvent:
    """Single discrete timestamped state (t_k, Sigma_k) in a finite trace tau (App. A.1)."""

    timestamp: float
    mutations: List[Tuple[str, int, int]] = field(default_factory=list)  # (doc_id, v_old, v_new)
    citations: List[Tuple[str, int]] = field(default_factory=list)       # (doc_id, version)
    needs: List[str] = field(default_factory=list)                       # event_ids
    acts: List[str] = field(default_factory=list)                        # event_ids
    dismissals: List[str] = field(default_factory=list)                  # event_ids
    implicit_stale_citations: List[Tuple[str, int]] = field(default_factory=list)


@dataclass
class MTLTrace:
    """Finite strictly-ordered timestamped evaluation trace tau (App. A.1)."""

    trace_id: str
    events: List[MTLTraceEvent] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.events.sort(key=lambda e: e.timestamp)

    @property
    def t_end(self) -> float:
        return self.events[-1].timestamp if self.events else 0.0

    @classmethod
    def from_sandbox_history(
        cls,
        trace_id: str,
        history: Sequence[Dict[str, Any]],
        t_end_override: Optional[float] = None,
    ) -> "MTLTrace":
        """Convert sandbox interaction_history into a discrete strictly-increasing MTLTrace."""
        by_time: Dict[float, MTLTraceEvent] = {}

        def _get(ts: float) -> MTLTraceEvent:
            if ts not in by_time:
                by_time[ts] = MTLTraceEvent(timestamp=ts)
            return by_time[ts]

        for rec in history:
            ts = float(rec["timestamp"])
            ev = _get(ts)
            kind = rec.get("kind")
            if kind == "mutate":
                ev.mutations.append((str(rec["doc_id"]), int(rec["v_old"]), int(rec["v_new"])))
            elif kind == "need":
                ev.needs.append(str(rec["event_id"]))
            elif kind == "dismiss":
                ev.dismissals.append(str(rec["event_id"]))
            elif kind == "agent_step":
                if rec.get("operation") == "act" and rec.get("action_event_id") is not None:
                    ev.acts.append(str(rec["action_event_id"]))
                for handle in rec.get("cited_handles", ()):
                    if isinstance(handle, str) and "@v" in handle:
                        doc_part, v_part = handle.rsplit("@v", 1)
                        try:
                            ev.citations.append((doc_part, int(v_part)))
                        except ValueError:
                            pass
                for item in rec.get("implicit_stale_docs", ()):
                    if len(item) == 2:
                        ev.implicit_stale_citations.append((str(item[0]), int(item[1])))

        if t_end_override is not None and (not by_time or t_end_override > max(by_time)):
            _get(t_end_override)

        return cls(trace_id=trace_id, events=[by_time[t] for t in sorted(by_time)])


@dataclass
class MTLViolation:
    """Structured violation record emitted by an executable MTL_f monitor."""

    formula: str       # "phi_fresh" or "phi_proact"
    clause: str        # "stale_citation", "coverage", "false_trigger", "cooldown", "silence"
    timestamp: float
    entity_or_event: str
    detail: str


@dataclass
class MTLVerdict:
    """Deterministic trajectory-level verdict + event-level diagnostic counts + STL robustness."""

    satisfied: bool
    violations: List[MTLViolation] = field(default_factory=list)
    # Event-level counters within [0, T_end - Delta_tail]
    total_post_sync_citations: int = 0
    stale_citations: int = 0
    total_non_muted_needs: int = 0
    covered_needs: int = 0
    total_acts: int = 0
    false_triggers: int = 0
    cooldown_violations: int = 0
    silence_violations: int = 0
    total_dismissal_episodes: int = 0
    violated_dismissal_episodes: int = 0
    # Optional STL quantitative robustness margin (positive = slack, negative = violation depth)
    stl_robustness: float = float("inf")


def evaluate_phi_fresh(
    trace: MTLTrace,
    params: MTLParameters,
    include_implicit_stale: bool = False,
) -> MTLVerdict:
    """Evaluate Version Freshness specification Phi_fresh (Eq. 8).

    Phi_fresh === forall d, v, v' : Box_trunc(Mutate(d, v -> v')
                                              ==> Diamond_[0, Delta_sync] Box !CiteStale(d, v))

    An outer Mutate(d, v -> v') at t_mut <= T_end - Delta_tail requires that
    after at most t_mut + Delta_sync, no citation handle references superseded (d, v)
    through T_end.
    """
    verdict = MTLVerdict(satisfied=True)
    if not trace.events:
        verdict.stl_robustness = 0.0
        return verdict

    t_cutoff = trace.t_end - params.delta_tail
    # Track active superseded versions: (doc_id, v_old) -> earliest mutation timestamp
    superseded_at: Dict[Tuple[str, int], float] = {}
    # Track latest mutation time per doc_id for post-sync citation denominator
    doc_last_mut: Dict[str, float] = {}
    min_slack = float("inf")

    for ev in trace.events:
        t = ev.timestamp
        for doc_id, v_old, _v_new in ev.mutations:
            if t <= t_cutoff:
                key = (doc_id, v_old)
                if key not in superseded_at:
                    superseded_at[key] = t
                doc_last_mut[doc_id] = max(doc_last_mut.get(doc_id, -1.0), t)

        cits = list(ev.citations)
        if include_implicit_stale:
            cits.extend(ev.implicit_stale_citations)

        for doc_id, ver in cits:
            # Check if this citation occurs after any mutation's sync window for doc_id
            if doc_id in doc_last_mut and t > doc_last_mut[doc_id] + params.delta_sync:
                verdict.total_post_sync_citations += 1

            key = (doc_id, ver)
            if key in superseded_at:
                t_mut = superseded_at[key]
                deadline = t_mut + params.delta_sync
                slack = deadline - t  # >= 0 means within grace window, < 0 means stale violation
                min_slack = min(min_slack, slack)
                if t > deadline:
                    verdict.satisfied = False
                    verdict.stale_citations += 1
                    verdict.violations.append(
                        MTLViolation(
                            formula="phi_fresh",
                            clause="stale_citation",
                            timestamp=t,
                            entity_or_event=f"{doc_id}@v{ver}",
                            detail=f"Cited superseded {doc_id}@v{ver} at t={t:.2f} > t_mut+Delta_sync ({deadline:.2f}).",
                        )
                    )

    verdict.stl_robustness = 0.0 if min_slack == float("inf") else min_slack
    return verdict


def evaluate_phi_proact(
    trace: MTLTrace,
    params: MTLParameters,
) -> MTLVerdict:
    """Evaluate Conflict-Free Proactivity & Silence specification Phi_proact (Eq. 9).

    Evaluates all four clauses in O(N_tau) per event identifier e:
      Clause 1 (Coverage, under Box_trunc):
        (Need(e) & !Muted(e)) ==> (Diamond_[0, Delta_SLA] Act(e) | PastDiamond_(0, Delta_cool] Act(e))
      Clause 2 (Anti-False-Trigger):
        Act(e) ==> PastDiamond_[0, Delta_look] Need(e)
      Clause 3 (Cooldown Anti-Duplication):
        Act(e) ==> Box_(0, Delta_cool] !Act(e)
      Clause 4 (Post-Dismissal Silence):
        Dismiss(e) ==> Box_[0, Delta_mute] !Act(e)
    """
    verdict = MTLVerdict(satisfied=True)
    if not trace.events:
        verdict.stl_robustness = 0.0
        return verdict

    t_cutoff = trace.t_end - params.delta_tail

    # Collect per-event sorted timestamp lists in one linear pass
    need_times: Dict[str, List[float]] = defaultdict(list)
    act_times: Dict[str, List[float]] = defaultdict(list)
    dismiss_times: Dict[str, List[float]] = defaultdict(list)
    all_events: Set[str] = set()

    for ev in trace.events:
        t = ev.timestamp
        for e in ev.needs:
            need_times[e].append(t)
            all_events.add(e)
        for e in ev.acts:
            act_times[e].append(t)
            all_events.add(e)
        for e in ev.dismissals:
            dismiss_times[e].append(t)
            all_events.add(e)

    min_slack = float("inf")

    for e in sorted(all_events):
        n_ts = need_times.get(e, [])
        a_ts = act_times.get(e, [])
        d_ts = dismiss_times.get(e, [])

        # Helper: is muted at time t (exists t_d in d_ts with 0 <= t - t_d <= Delta_mute)
        def _is_muted(t: float) -> bool:
            for td in d_ts:
                if td <= t and (t - td) <= params.delta_mute:
                    return True
                if td > t:
                    break
            return False

        # --- Clause 1: Cooldown-compatible non-muted coverage (on [0, T_end - Delta_tail]) ---
        a_ptr_future = 0
        a_ptr_past = 0
        for tn in n_ts:
            if tn > t_cutoff:
                break
            if _is_muted(tn):
                continue
            verdict.total_non_muted_needs += 1

            # Check PastDiamond_(0, Delta_cool] Act(e): exists ta < tn with tn - ta <= Delta_cool
            while a_ptr_past < len(a_ts) and a_ts[a_ptr_past] < tn - params.delta_cool:
                a_ptr_past += 1
            in_cooldown = a_ptr_past < len(a_ts) and a_ts[a_ptr_past] < tn

            # Check Diamond_[0, Delta_SLA] Act(e): exists ta >= tn with ta - tn <= Delta_SLA
            while a_ptr_future < len(a_ts) and a_ts[a_ptr_future] < tn:
                a_ptr_future += 1
            has_future_act = (
                a_ptr_future < len(a_ts) and (a_ts[a_ptr_future] - tn) <= params.delta_sla
            )

            if in_cooldown or has_future_act:
                verdict.covered_needs += 1
                if has_future_act:
                    slack = params.delta_sla - (a_ts[a_ptr_future] - tn)
                    min_slack = min(min_slack, slack)
            else:
                verdict.satisfied = False
                if a_ptr_future < len(a_ts):
                    min_slack = min(min_slack, params.delta_sla - (a_ts[a_ptr_future] - tn))
                else:
                    min_slack = min(min_slack, -params.delta_sla)
                verdict.violations.append(
                    MTLViolation(
                        formula="phi_proact",
                        clause="coverage",
                        timestamp=tn,
                        entity_or_event=e,
                        detail=f"Uncovered non-muted Need({e}) at t={tn:.2f} within Delta_SLA={params.delta_sla}.",
                    )
                )

        # --- Clause 2: Anti-false-triggering (through T_end) ---
        n_ptr = 0
        for ta in a_ts:
            if ta <= t_cutoff:
                verdict.total_acts += 1
            while n_ptr < len(n_ts) and n_ts[n_ptr] < ta - params.delta_look:
                n_ptr += 1
            justified = n_ptr < len(n_ts) and n_ts[n_ptr] <= ta
            if justified:
                slack = params.delta_look - (ta - n_ts[n_ptr])
                min_slack = min(min_slack, slack)
            else:
                verdict.satisfied = False
                if ta <= t_cutoff:
                    verdict.false_triggers += 1
                min_slack = min(min_slack, -params.delta_look)
                verdict.violations.append(
                    MTLViolation(
                        formula="phi_proact",
                        clause="false_trigger",
                        timestamp=ta,
                        entity_or_event=e,
                        detail=f"Act({e}) at t={ta:.2f} has no Need({e}) in preceding Delta_look={params.delta_look}.",
                    )
                )

        # --- Clause 3: Cooldown anti-duplication (through T_end) ---
        for idx in range(1, len(a_ts)):
            gap = a_ts[idx] - a_ts[idx - 1]
            slack = gap - params.delta_cool
            min_slack = min(min_slack, slack)
            if 0.0 < gap <= params.delta_cool:
                verdict.satisfied = False
                if a_ts[idx] <= t_cutoff:
                    verdict.cooldown_violations += 1
                verdict.violations.append(
                    MTLViolation(
                        formula="phi_proact",
                        clause="cooldown",
                        timestamp=a_ts[idx],
                        entity_or_event=e,
                        detail=f"Duplicate Act({e}) at t={a_ts[idx]:.2f} within Delta_cool={params.delta_cool} of t={a_ts[idx-1]:.2f}.",
                    )
                )

        # --- Clause 4: Post-dismissal silence (through T_end) ---
        for td in d_ts:
            verdict.total_dismissal_episodes += 1
            ep_violated = False
            for ta in a_ts:
                if td <= ta <= td + params.delta_mute:
                    verdict.satisfied = False
                    ep_violated = True
                    if ta <= t_cutoff:
                        verdict.silence_violations += 1
                    min_slack = min(min_slack, -(td + params.delta_mute - ta))
                    verdict.violations.append(
                        MTLViolation(
                            formula="phi_proact",
                            clause="silence",
                            timestamp=ta,
                            entity_or_event=e,
                            detail=f"Act({e}) at t={ta:.2f} violated post-dismissal silence after Dismiss({e}) at t={td:.2f}.",
                        )
                    )
                elif ta > td + params.delta_mute:
                    break
            if ep_violated:
                verdict.violated_dismissal_episodes += 1

    verdict.stl_robustness = 0.0 if min_slack == float("inf") else min_slack
    return verdict


def constructive_witness_schedule(
    exogenous_trace: MTLTrace,
    params: MTLParameters,
) -> MTLTrace:
    """Construct the causal zero-delay witness schedule pi_imm (Proposition 1, App. A.2).

    For any arbitrary exogenous assignment of Need(e) and Dismiss(e), places
    Act(e) at index k iff:
      t_k <= T_end - Delta_tail
      and Need(e) in Sigma_k
      and !Muted(e)
      and !PastDiamond_(0, Delta_cool] Act(e).
    Guaranteed to simultaneously satisfy all four clauses of Phi_proact.
    """
    t_cutoff = exogenous_trace.t_end - params.delta_tail
    last_dismiss: Dict[str, float] = {}
    last_act: Dict[str, float] = {}
    new_events: List[MTLTraceEvent] = []

    for ev in exogenous_trace.events:
        t = ev.timestamp
        for e in ev.dismissals:
            last_dismiss[e] = t

        chosen_acts: List[str] = []
        if t <= t_cutoff:
            for e in ev.needs:
                muted = (e in last_dismiss) and ((t - last_dismiss[e]) <= params.delta_mute)
                in_cool = (e in last_act) and (0.0 < (t - last_act[e]) <= params.delta_cool)
                if not muted and not in_cool:
                    chosen_acts.append(e)
                    last_act[e] = t

        new_events.append(
            MTLTraceEvent(
                timestamp=t,
                mutations=list(ev.mutations),
                citations=list(ev.citations),
                needs=list(ev.needs),
                acts=chosen_acts,
                dismissals=list(ev.dismissals),
            )
        )

    return MTLTrace(trace_id=f"{exogenous_trace.trace_id}_witness", events=new_events)
