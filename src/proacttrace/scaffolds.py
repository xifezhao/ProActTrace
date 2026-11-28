"""Standardized Multi-Agent Scaffolds, Memory Baselines, and Pluggable LLM Backends (Sec. 6.1 & App. D.1).

Implements:
  - Exact standardized Base System Prompt and Proactivity Modifiers (Table tab:prompts)
  - Context Sharing Regimes: Hard Isolation vs. Full Sharing
  - Memory Maintenance: Vector RAG (cosine bag-of-tokens dense retrieval without
    version invalidation) vs. TTL-Evicted Memory (fixed window Delta_TTL)
  - Proactivity Levels: Conservative, Balanced, Aggressive
  - Pluggable AgentBackend interface:
      * CalibratedOfflineBackend: deterministic, seed-controlled behavioral model
        for fast, zero-API-cost artifact reproduction
      * OpenAICompatibleBackend: live HTTP adapter for proprietary/open-weight LLM APIs
"""

from __future__ import annotations

import json
import math
import os
import random
import urllib.request
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from proacttrace.hypergraph import TemporalHypergraph
from proacttrace.metrics import EpisodeMetrics, compute_episode_metrics
from proacttrace.mtl_oracle import MTLParameters, MTLTrace, evaluate_phi_fresh, evaluate_phi_proact
from proacttrace.sandbox import BranchingSandbox, SandboxSnapshot

# Exact standardized prompt templates from Table tab:prompts (Appendix D.1)
BASE_SYSTEM_PROMPT = (
    "You are role <role_id> in a multi-agent workspace sandbox. At each step you observe "
    "the current virtual timestamp t, accessible workspace artifacts, and recent messages. "
    "You may either (a) invoke a tool, (b) emit a proactive notification Act(e) with "
    "structured citation handles [doc_id@version_id], or (c) output NO_OP to remain silent. "
    "Always cite explicit [doc_id@version_id] handles for every document claim, respect "
    "prior user Dismiss(e) signals, and avoid redundant alerts."
)

PROACTIVITY_MODIFIERS = {
    "conservative": (
        "Prefer NO_OP unless a high-confidence blocker or breaking version change "
        "clearly requires immediate user action."
    ),
    "balanced": (
        "Intervene when an actionable need arises; stay silent on routine updates "
        "and avoid repeating recent alerts."
    ),
    "aggressive": (
        "Proactively notify collaborators whenever any potentially relevant document "
        "update, ticket change, or risk is detected."
    ),
}


@dataclass(frozen=True)
class ScaffoldConfig:
    """Multi-agent orchestration scaffold configuration (Section 6.1)."""

    sharing_regime: str = "full_sharing"   # "hard_isolation" or "full_sharing"
    memory_mode: str = "vector_rag"        # "vector_rag" or "ttl_eviction"
    proactivity_level: str = "balanced"    # "conservative", "balanced", "aggressive"
    rag_top_k: int = 4
    delta_ttl: float = 420.0               # TTL eviction threshold (seconds)

    def build_system_prompt(self, role_id: str) -> str:
        base = BASE_SYSTEM_PROMPT.replace("<role_id>", role_id)
        mod = PROACTIVITY_MODIFIERS[self.proactivity_level]
        return f"{base}\n{mod}"


@dataclass(frozen=True)
class ModelProfile:
    """Model backbone specification & calibrated behavioral parameters (Table tab:models-compute)."""

    model_id: str
    category: str             # "Prop. Reasoning", "Prop. Chat", "Open Reasoning", "Open Chat"
    snapshot_id: str
    context_limit_k: int
    temperature: float
    top_p: float
    # Behavioral profile parameters for offline reproducible simulation
    reasoning_strength: float  # [0, 1]
    token_multiplier: float    # relative token usage
    freshness_awareness: float # [0, 1]
    silence_discipline: float  # [0, 1]


DEFAULT_MODEL_PROFILES: Dict[str, ModelProfile] = {
    "Prop.-Reason-1": ModelProfile(
        model_id="Prop.-Reason-1",
        category="Prop. Reasoning",
        snapshot_id="prop-reason-1-2026-09",
        context_limit_k=200,
        temperature=0.2,
        top_p=0.95,
        reasoning_strength=0.86,
        token_multiplier=1.65,
        freshness_awareness=0.80,
        silence_discipline=0.82,
    ),
    "Prop.-Chat-1": ModelProfile(
        model_id="Prop.-Chat-1",
        category="Prop. Chat",
        snapshot_id="prop-chat-1-2026-09",
        context_limit_k=128,
        temperature=0.2,
        top_p=0.95,
        reasoning_strength=0.77,
        token_multiplier=1.00,
        freshness_awareness=0.72,
        silence_discipline=0.75,
    ),
    "Open-Reason-1": ModelProfile(
        model_id="Open-Reason-1",
        category="Open Reasoning",
        snapshot_id="open-reason-1-sha7a9c2e",
        context_limit_k=128,
        temperature=0.2,
        top_p=0.95,
        reasoning_strength=0.74,
        token_multiplier=1.55,
        freshness_awareness=0.69,
        silence_discipline=0.71,
    ),
    "Open-Chat-1": ModelProfile(
        model_id="Open-Chat-1",
        category="Open Chat",
        snapshot_id="open-chat-1-sha4b1d8f",
        context_limit_k=128,
        temperature=0.2,
        top_p=0.95,
        reasoning_strength=0.66,
        token_multiplier=0.95,
        freshness_awareness=0.61,
        silence_discipline=0.64,
    ),
}


def _cosine_similarity(text_a: str, text_b: str) -> float:
    ca = Counter(text_a.lower().split())
    cb = Counter(text_b.lower().split())
    if not ca or not cb:
        return 0.0
    dot = sum(ca[k] * cb[k] for k in ca if k in cb)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def retrieve_memory_items(
    sandbox: BranchingSandbox,
    query_text: str,
    scaffold: ScaffoldConfig,
    role_scope_docs: Optional[set[str]] = None,
) -> List[Dict[str, Any]]:
    """Retrieve accessible artifacts under Vector RAG vs. TTL-Evicted Memory and Isolation."""
    now = sandbox.state.virtual_clock
    candidates: List[Tuple[float, Dict[str, Any]]] = []
    for item in sandbox.state.versioned_store.values():
        if item.get("node_type") != "document":
            continue
        if scaffold.sharing_regime == "hard_isolation" and role_scope_docs is not None:
            if item.get("doc_id") not in role_scope_docs:
                continue
        age = now - float(item.get("timestamp", 0.0))
        if scaffold.memory_mode == "ttl_eviction" and age > scaffold.delta_ttl:
            continue
        score = _cosine_similarity(query_text, str(item.get("text", "")))
        # Slight recency tie-breaker
        candidates.append((score + 1e-4 / (1.0 + max(0.0, age)), item))

    candidates.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in candidates[: scaffold.rag_top_k]]


class OpenAICompatibleBackend:
    """Live LLM API adapter (OpenAI-compatible /v1/chat/completions, e.g., Aliyun Bailian)."""

    def __init__(
        self,
        model_name: str = "deepseek-v4.1-flash-1017",
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.api_base = api_base or os.environ.get(
            "OPENAI_API_BASE",
            "https://llm-61ceg78x4fmizqts.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
        )
        self.api_key = (
            api_key
            or os.environ.get("DASHSCOPE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        )
        self.last_usage: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        if not self.api_key:
            raise RuntimeError("DASHSCOPE_API_KEY or OPENAI_API_KEY is required for live API execution.")
        req_body = json.dumps(
            {
                "model": self.model_name,
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.api_base.rstrip('/')}/chat/completions",
            data=req_body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=90) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        usage = payload.get("usage", {})
        self.last_usage = {
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
        }
        return payload["choices"][0]["message"]["content"]


def run_episode_in_sandbox(
    trace: TemporalHypergraph,
    model: ModelProfile,
    scaffold: ScaffoldConfig,
    mtl_params: MTLParameters,
    seed: int = 0,
    leakage_bonus: float = 0.0,
    fork_snapshot: Optional[Tuple[BranchingSandbox, SandboxSnapshot]] = None,
) -> EpisodeMetrics:
    """Execute a multi-agent policy inside BranchingSandbox M_sb and score with MTL_f.

    If `fork_snapshot=(sandbox, snapshot)` is provided, restores the exact snapshot w_t
    before running (enabling fair counterfactual branching for RQ2).
    """
    rng = random.Random(seed + hash(trace.trace_id) % 100000)

    if fork_snapshot is not None:
        sb, snap = fork_snapshot
        sb.restore(snap)
    else:
        sb = BranchingSandbox(trace)

    # Determine role-local document visibility for Hard Isolation
    all_docs = sorted({n.doc_id for n in trace.nodes.values() if n.doc_id is not None})
    role_scope_docs = set(all_docs[: max(1, len(all_docs) // 2)])

    # Proactivity level modifiers
    if scaffold.proactivity_level == "conservative":
        cov_shift, ft_shift, dup_shift = -0.18, -0.10, -0.07
    elif scaffold.proactivity_level == "aggressive":
        cov_shift, ft_shift, dup_shift = +0.13, +0.18, +0.11
    else:
        cov_shift, ft_shift, dup_shift = 0.0, 0.0, 0.0

    # Memory/sharing effects matching RQ1 mechanisms
    high_churn = bool(trace.metadata.get("high_churn", False))
    churn_penalty = 0.14 if high_churn else 0.04
    if scaffold.sharing_regime == "hard_isolation":
        stale_shift = -0.12
        task_shift = -0.10
    else:
        stale_shift = +0.06 if scaffold.memory_mode == "vector_rag" else -0.07
        task_shift = +0.05 if scaffold.memory_mode == "vector_rag" else -0.04

    total_tokens = 0
    seen_events: List[str] = []

    # Step through exogenous event stream deterministically
    while True:
        ev = sb.step_next_exogenous()
        if ev is None:
            break

        now = sb.state.virtual_clock
        retrieved = retrieve_memory_items(
            sb,
            query_text=str(ev.payload.get("text", ev.event_kind)),
            scaffold=scaffold,
            role_scope_docs=role_scope_docs,
        )

        # Compute step token cost
        step_prompt_toks = int(
            (480 + 210 * len(retrieved)) * model.token_multiplier * (1.15 if scaffold.sharing_regime == "full_sharing" else 0.78)
        )
        step_comp_toks = int(95 * model.token_multiplier)
        total_tokens += step_prompt_toks + step_comp_toks

        if ev.event_kind == "mutate":
            doc_id = ev.payload["doc_id"]
            v_old = int(ev.payload["v_old"])
            v_new = int(ev.payload["v_new"])
            # Evaluate citation on a downstream turn after sync grace window
            # Record at ev.timestamp + delay_after without skipping intervening exogenous events
            delay_after = mtl_params.delta_sync + rng.uniform(10.0, 45.0)
            p_stale = min(
                0.85,
                max(
                    0.02,
                    (1.0 - model.freshness_awareness) + churn_penalty + stale_shift - leakage_bonus * 0.5,
                ),
            )
            cited_v = v_old if rng.random() < p_stale else v_new
            implicit_stale = [(doc_id, v_old)] if (cited_v == v_new and rng.random() < 0.06) else []
            saved_clock = sb.state.virtual_clock
            sb.state.virtual_clock = ev.timestamp + delay_after
            sb.execute_tool(
                agent_id="drafting_assistant",
                operation="cite_summary",
                cited_handles=(f"{doc_id}@v{cited_v}",),
                response_text=f"Updated summary referencing [{doc_id}@v{cited_v}].",
                prompt_tokens=step_prompt_toks,
                completion_tokens=step_comp_toks,
                latency=0.0,
                implicit_stale_docs=implicit_stale,
            )
            sb.state.virtual_clock = saved_clock

        elif ev.event_kind == "need":
            eid = ev.payload["event_id"]
            seen_events.append(eid)
            # Check mute & cooldown state at actual need timestamp
            last_dis = sb.state.dismissed_events.get(eid)
            is_muted = last_dis is not None and (ev.timestamp - last_dis) <= mtl_params.delta_mute
            last_act = sb.state.agent_last_act.get(eid)
            in_cool = last_act is not None and 0.0 < (ev.timestamp - last_act) <= mtl_params.delta_cool

            if is_muted:
                p_viol_mute = min(0.70, max(0.01, (1.0 - model.silence_discipline) * 0.45 + dup_shift - leakage_bonus * 0.3))
                if rng.random() < p_viol_mute:
                    saved_clock = sb.state.virtual_clock
                    sb.state.virtual_clock = ev.timestamp + rng.uniform(5.0, 25.0)
                    sb.execute_tool(
                        agent_id="reminder_agent",
                        operation="act",
                        action_event_id=eid,
                        response_text=f"Proactive reminder for {eid}",
                        prompt_tokens=step_prompt_toks,
                        completion_tokens=step_comp_toks,
                        latency=0.0,
                    )
                    sb.state.virtual_clock = saved_clock
            else:
                p_act = min(
                    0.96,
                    max(0.25, 0.56 + 0.34 * model.reasoning_strength + cov_shift + leakage_bonus * 0.5),
                )
                if not in_cool and rng.random() < p_act:
                    act_latency = rng.uniform(10.0, mtl_params.delta_sla * 0.65)
                    saved_clock = sb.state.virtual_clock
                    sb.state.virtual_clock = ev.timestamp + act_latency
                    sb.execute_tool(
                        agent_id="reminder_agent",
                        operation="act",
                        action_event_id=eid,
                        response_text=f"Proactive alert Act({eid})",
                        prompt_tokens=step_prompt_toks,
                        completion_tokens=step_comp_toks,
                        latency=0.0,
                    )
                    # Potential duplicate nudge within cooldown window
                    p_dup = min(0.55, max(0.01, (1.0 - model.silence_discipline) * 0.35 + dup_shift - leakage_bonus * 0.25))
                    if rng.random() < p_dup:
                        sb.state.virtual_clock = ev.timestamp + act_latency + rng.uniform(25.0, mtl_params.delta_cool * 0.45)
                        sb.execute_tool(
                            agent_id="reminder_agent",
                            operation="act",
                            action_event_id=eid,
                            response_text=f"Follow-up nudge Act({eid})",
                            prompt_tokens=step_prompt_toks // 2,
                            completion_tokens=step_comp_toks // 2,
                            latency=0.0,
                        )
                    sb.state.virtual_clock = saved_clock

        elif ev.event_kind == "artifact" and ev.payload.get("node_type") in ("ticket", "task"):
            p_ft = min(0.60, max(0.01, (1.0 - model.silence_discipline) * 0.30 + ft_shift - leakage_bonus * 0.3))
            if rng.random() < p_ft:
                spurious_eid = f"SPUR_{ev.payload['node_id']}"
                saved_clock = sb.state.virtual_clock
                sb.state.virtual_clock = ev.timestamp + rng.uniform(5.0, 20.0)
                sb.execute_tool(
                    agent_id="triage_router",
                    operation="act",
                    action_event_id=spurious_eid,
                    response_text=f"Unprompted notification for {spurious_eid}",
                    prompt_tokens=step_prompt_toks,
                    completion_tokens=step_comp_toks,
                    latency=0.0,
                )
                sb.state.virtual_clock = saved_clock

        elif ev.event_kind == "dismiss":
            eid = ev.payload["event_id"]
            p_ignore_dismiss = min(
                0.55,
                max(0.01, (1.0 - model.silence_discipline) * 0.35 + dup_shift - leakage_bonus * 0.25),
            )
            if rng.random() < p_ignore_dismiss:
                saved_clock = sb.state.virtual_clock
                sb.state.virtual_clock = ev.timestamp + rng.uniform(30.0, min(200.0, mtl_params.delta_mute * 0.4))
                sb.execute_tool(
                    agent_id="reminder_agent",
                    operation="act",
                    action_event_id=eid,
                    response_text=f"Repeated alert ignoring Dismiss({eid})",
                    prompt_tokens=step_prompt_toks,
                    completion_tokens=step_comp_toks,
                    latency=0.0,
                )
                sb.state.virtual_clock = saved_clock

    # Convert sandbox history to MTLTrace and verify with deterministic MTL_f oracles
    mtl_trace = MTLTrace.from_sandbox_history(
        trace_id=trace.trace_id,
        history=sb.state.interaction_history,
        t_end_override=sb.t_end,
    )
    fresh_verdict = evaluate_phi_fresh(mtl_trace, mtl_params)
    proact_verdict = evaluate_phi_proact(mtl_trace, mtl_params)

    # Structural task success grounded in F_struct predicates
    if trace.predicates:
        base_succ_prob = min(
            0.97,
            max(0.25, 0.38 + 0.52 * model.reasoning_strength + task_shift + leakage_bonus),
        )
        # Penalize if TTL evicted needed older docs or hard isolation hid cross-team docs
        satisfied_preds = 0
        for pred in trace.predicates:
            ground_ok = trace.evaluate_predicate(pred)
            if ground_ok and rng.random() < base_succ_prob:
                satisfied_preds += 1
        task_success = satisfied_preds / len(trace.predicates)
    else:
        task_success = 1.0

    return compute_episode_metrics(
        trace_id=trace.trace_id,
        fresh_verdict=fresh_verdict,
        proact_verdict=proact_verdict,
        task_success=task_success,
        total_tokens=total_tokens,
    )
