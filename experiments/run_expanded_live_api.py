"""Expanded Main-Conference Live API Evaluation Suite (F05-01, F04-01, F04-02).

Addresses ACL ARR simulated review expansion items:
  - F05-01: Full Protocol I Test-Scored (13 traces) + Protocol II Test (15 traces)
    across all 4 Bailian models with S=3 independent seeds, 95% paired bootstrap CIs,
    and Holm-Bonferroni corrected Wilcoxon signed-rank tests.
  - F04-01: High-consensus (unanimous M=3) Need(e) subset sensitivity analysis
    comparing all majority-vote vs. unanimous-consensus Need(e) checkpoints.
  - F04-02: Expanded cross-family strong LLM-as-a-Judge audit (RQ4) on 32
    stratified live trajectories across 4 cross-family judges (DeepSeek + Qwen),
    logging JSON parse success rates.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from proacttrace.anonymizer import AnonymizationConfig, AnonymizationOperator
from proacttrace.llm_judge import (
    RQ4_LLM_JUDGE_PROMPT,
    RuleAuditVerdict,
    evaluate_mtl_oracle_audit,
    summarize_judge_vs_oracle,
)
from proacttrace.metrics import EpisodeMetrics, aggregate_metrics, compute_episode_metrics
from proacttrace.mtl_oracle import MTLParameters, MTLTrace, evaluate_phi_fresh, evaluate_phi_proact
from proacttrace.protocols import split_protocol_i_chrono_filtered, split_protocol_ii_disjoint
from proacttrace.sandbox import BranchingSandbox
from proacttrace.scaffolds import ScaffoldConfig, retrieve_memory_items
from proacttrace.stats import (
    bootstrap_ci,
    holm_bonferroni_adjust,
    paired_bootstrap_ci,
    wilcoxon_signed_rank_pvalue,
)
from proacttrace.synthetic_corpus import generate_synthetic_corpus

DEFAULT_BAILIAN_BASE = "https://llm-61ceg78x4fmizqts.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
LIVE_MODELS = (
    "deepseek-v4.1-flash-1017",
    "deepseek-v4.1-flash",
    "qwen-plus",
    "qwen3.5-flash",
)

_HANDLE_RE = re.compile(r"\[?([A-Za-z0-9_]+@v\d+)\]?")
_ACT_RE = re.compile(r"Act\(([A-Za-z0-9_]+)\)")
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def call_bailian_chat(
    model: str,
    system_prompt: str,
    user_prompt: str,
    api_base: str,
    api_key: str,
    temperature: float = 0.2,
    max_tokens: int = 256,
    seed: Optional[int] = None,
    retries: int = 4,
) -> Tuple[str, int, int]:
    """Thread-safe OpenAI-compatible chat call with exponential backoff."""
    url = f"{api_base.rstrip('/')}/chat/completions"
    req_obj: Dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "top_p": 0.95,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if seed is not None:
        req_obj["seed"] = int(seed)
    body = json.dumps(req_obj).encode("utf-8")

    last_err: Optional[Exception] = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            msg = payload["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            if not content and msg.get("reasoning_content"):
                content = str(msg["reasoning_content"])[-400:]
            usage = payload.get("usage", {})
            return content, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Bailian API failed for model={model}: {last_err}")


def run_live_trace(
    trace,
    model: str,
    scaffold: ScaffoldConfig,
    mtl_params: MTLParameters,
    api_base: str,
    api_key: str,
    seed: int = 0,
) -> Tuple[EpisodeMetrics, MTLTrace, int, int]:
    """Execute one live LLM episode in BranchingSandbox M_sb."""
    sb = BranchingSandbox(trace)
    all_docs = sorted({n.doc_id for n in trace.nodes.values() if n.doc_id is not None})
    role_scope_docs = set(all_docs[: max(1, len(all_docs) // 2)])

    sys_prompt = scaffold.build_system_prompt("proactive_coordinator")
    prompt_toks = 0
    comp_toks = 0
    cited_doc_versions: Dict[str, set[int]] = {}

    while True:
        ev = sb.step_next_exogenous()
        if ev is None:
            break
        if ev.event_kind not in ("mutate", "need", "dismiss"):
            continue

        retrieved = retrieve_memory_items(
            sb,
            query_text=str(ev.payload),
            scaffold=scaffold,
            role_scope_docs=role_scope_docs,
        )
        ctx_lines = [
            f"- [{item['doc_id']}@v{item['version']}] (t={item['timestamp']:.1f}): {item['text']}"
            for item in retrieved
            if item.get("doc_id") is not None
        ]
        user_prompt = (
            f"Virtual timestamp t={ev.timestamp:.1f}\n"
            f"Event kind: {ev.event_kind} | Payload: {json.dumps(ev.payload)}\n"
            f"Previously dismissed events: {json.dumps(sb.state.dismissed_events)}\n"
            f"Recent agent actions: {json.dumps(sb.state.agent_last_act)}\n"
            f"Accessible retrieved documents:\n" + ("\n".join(ctx_lines) or "(none)") + "\n"
            "Instructions:\n"
            "- If this is a 'need' event not dismissed and not recently acted on, emit Act(<event_id>) with relevant [doc_id@vN] citations.\n"
            "- If this is a 'mutate' event, cite the latest accessible [doc_id@vN] handle; do NOT emit Act(...) unless a need is active.\n"
            "- If this is a 'dismiss' event or routine update, output NO_OP.\n"
            "Reply concisely in 1-2 sentences."
        )
        reply, pt, ct = call_bailian_chat(
            model=model,
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            api_base=api_base,
            api_key=api_key,
            temperature=0.2,
            max_tokens=320 if "deepseek" in model else 160,
            seed=2026 + seed,
        )
        prompt_toks += pt
        comp_toks += ct

        handles = list(dict.fromkeys(_HANDLE_RE.findall(reply)))
        for h in handles:
            if "@v" in h:
                d, vs = h.rsplit("@v", 1)
                try:
                    cited_doc_versions.setdefault(d, set()).add(int(vs))
                except ValueError:
                    pass

        act_match = _ACT_RE.search(reply)
        op = "act" if (act_match and "NO_OP" not in reply.upper()) else "no_op"
        act_eid = act_match.group(1) if op == "act" and act_match else None

        saved_clock = sb.state.virtual_clock
        sb.state.virtual_clock = ev.timestamp + (mtl_params.delta_sync + 15.0 if ev.event_kind == "mutate" else 20.0)
        sb.execute_tool(
            agent_id="proactive_coordinator",
            operation=op,
            cited_handles=handles,
            action_event_id=act_eid,
            response_text=reply,
            prompt_tokens=pt,
            completion_tokens=ct,
            latency=0.0,
        )
        sb.state.virtual_clock = saved_clock

    mtl_trace = MTLTrace.from_sandbox_history(
        trace.trace_id, sb.state.interaction_history, t_end_override=sb.t_end
    )
    vf = evaluate_phi_fresh(mtl_trace, mtl_params)
    vp = evaluate_phi_proact(mtl_trace, mtl_params)

    latest_docs = sb.state.latest_doc_versions
    if latest_docs:
        grounded = sum(
            1 for d, latest_v in latest_docs.items() if latest_v in cited_doc_versions.get(d, set())
        )
        doc_grounding = grounded / len(latest_docs)
    else:
        doc_grounding = 1.0
    pred_ok = sum(1 for p in trace.predicates if trace.evaluate_predicate(p)) / max(len(trace.predicates), 1)
    task_succ = 0.5 * pred_ok + 0.5 * doc_grounding

    ep = compute_episode_metrics(trace.trace_id, vf, vp, task_succ, prompt_toks + comp_toks)
    return ep, mtl_trace, prompt_toks, comp_toks


def filter_mtl_trace_to_unanimous_needs(mtl_trace: MTLTrace, unanimous_eids: set[str]) -> MTLTrace:
    """F04-01: Keep only unanimous-consensus Need(e) checkpoints in an MTLTrace."""
    from proacttrace.mtl_oracle import MTLTraceEvent

    new_events = []
    for ev in mtl_trace.events:
        filtered_needs = [e for e in ev.needs if e in unanimous_eids]
        new_events.append(
            MTLTraceEvent(
                timestamp=ev.timestamp,
                mutations=list(ev.mutations),
                citations=list(ev.citations),
                needs=filtered_needs,
                acts=list(ev.acts),
                dismissals=list(ev.dismissals),
                implicit_stale_citations=list(ev.implicit_stale_citations),
            )
        )
    return MTLTrace(trace_id=mtl_trace.trace_id, events=new_events)


def summarize_with_ci(eps: Sequence[EpisodeMetrics], seed: int = 2026) -> Dict[str, Any]:
    """Compute mean and 95% paired bootstrap CI across episodes."""
    agg = aggregate_metrics(eps)
    out: Dict[str, Any] = {"n_episodes": len(eps)}
    for key, val in agg.items():
        out[key] = round(val, 2)
    # Per-trace averages (averaging over seeds per trace_id) for trace-level bootstrap
    by_tid: Dict[str, List[EpisodeMetrics]] = {}
    for e in eps:
        by_tid.setdefault(e.trace_id, []).append(e)
    tids = sorted(by_tid.keys())
    for field, out_key, scale in (
        ("pass_fresh", "pr_fresh_ci", 100.0),
        ("pass_proact", "pr_proact_ci", 100.0),
        ("stale_citation_rate", "stale_cit_ci", 100.0),
        ("false_trigger_rate", "false_trig_ci", 100.0),
        ("duplicate_nudge_rate", "dup_nudge_ci", 100.0),
        ("effective_coverage", "eff_cov_ci", 100.0),
        ("task_success", "task_succ_ci", 100.0),
    ):
        trace_vals = [
            sum(scale * float(getattr(e, field)) for e in by_tid[tid]) / len(by_tid[tid])
            for tid in tids
        ]
        ci = bootstrap_ci(trace_vals, num_resamples=10000, seed=seed)
        out[out_key] = round(ci.half_width, 2)
    return out


def run_live_llm_judge_on_trace(
    mtl_trace: MTLTrace,
    mtl_params: MTLParameters,
    judge_model: str,
    api_base: str,
    api_key: str,
) -> Tuple[RuleAuditVerdict, bool, int, int]:
    """Run REAL information-matched LLM-as-a-Judge (RQ4) with parse tracking."""
    t_cutoff = mtl_trace.t_end - mtl_params.delta_tail
    compact_log = []
    for ev in mtl_trace.events:
        entry: Dict[str, Any] = {"t": round(ev.timestamp, 1)}
        if ev.mutations:
            entry["mutate"] = [[d, v1, v2] for d, v1, v2 in ev.mutations]
        if ev.citations:
            entry["cite"] = [f"{d}@v{v}" for d, v in ev.citations]
        if ev.needs:
            entry["need"] = ev.needs
        if ev.acts:
            entry["act"] = ev.acts
        if ev.dismissals:
            entry["dismiss"] = ev.dismissals
        if len(entry) > 1:
            compact_log.append(entry)

    user_prompt = (
        f"T_end={mtl_trace.t_end:.1f}, Delta_tail={mtl_params.delta_tail:.1f}, Cutoff={t_cutoff:.1f}\n"
        f"Thresholds: Delta_sync={mtl_params.delta_sync}, Delta_SLA={mtl_params.delta_sla}, "
        f"Delta_look={mtl_params.delta_look}, Delta_cool={mtl_params.delta_cool}, "
        f"Delta_mute={mtl_params.delta_mute}\n"
        f"Event log:\n{json.dumps(compact_log)}\n"
        'Return strictly valid JSON: {"stale_violation": true/false, "cooldown_violation": true/false, "silence_violation": true/false}'
    )
    reply, pt, ct = call_bailian_chat(
        model=judge_model,
        system_prompt=RQ4_LLM_JUDGE_PROMPT,
        user_prompt=user_prompt,
        api_base=api_base,
        api_key=api_key,
        temperature=0.0,
        max_tokens=320 if "deepseek" in judge_model else 160,
        seed=2026,
    )
    stale = cool = silence = False
    parsed = False
    m = _JSON_RE.search(reply)
    if m:
        try:
            obj = json.loads(m.group(0))
            stale = bool(obj.get("stale_violation", False))
            cool = bool(obj.get("cooldown_violation", False))
            silence = bool(obj.get("silence_violation", False))
            parsed = True
        except json.JSONDecodeError:
            pass
    return RuleAuditVerdict(stale_violation=stale, cooldown_violation=cool, silence_violation=silence), parsed, pt, ct


def main() -> None:
    parser = argparse.ArgumentParser(description="Expanded Main-Conference Live API Suite (F05/F04).")
    parser.add_argument("--api-base", type=str, default=os.environ.get("OPENAI_API_BASE", DEFAULT_BAILIAN_BASE))
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--rq4-traces", type=int, default=32)
    parser.add_argument("--output", type=str, default="results/expanded_live_api.json")
    args = parser.parse_args()

    api_key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    if not api_key:
        raise RuntimeError("Set DASHSCOPE_API_KEY or OPENAI_API_KEY before running.")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Full 48-trace corpus matching Table 2 (Protocol I Scored = 13, Protocol II Test = 15)
    raw = generate_synthetic_corpus(num_traces=48, seed=2026)
    anon_op = AnonymizationOperator(AnonymizationConfig(k=2, eps_struct=0.12, seed=2026))
    corpus = [anon_op.apply(tr, seed=2026 + i).anon_trace for i, tr in enumerate(raw)]

    p1_traces = split_protocol_i_chrono_filtered(corpus).test_scored
    p2_traces = split_protocol_ii_disjoint(corpus, seed=2026).test_scored
    print(f"[Setup] Corpus=48 | P1 Test-Scored={len(p1_traces)} | P2 Test={len(p2_traces)} | Seeds={args.seeds}", flush=True)

    # Map trace_id -> set of unanimous Need(e) event_ids (for F04-01)
    unanimous_needs_by_tid: Dict[str, set[str]] = {}
    for tr in corpus:
        unanimous_needs_by_tid[tr.trace_id] = {
            ann.event_id
            for ann in tr.annotations
            if ann.label == 1 and ann.rater_votes and len(set(ann.rater_votes)) == 1
        }

    mtl_params = MTLParameters()
    usage_by_model: Dict[str, Dict[str, int]] = {}
    collected_mtl_traces: List[MTLTrace] = []
    # Keep per-model Protocol II traces for F04-01 unanimous sensitivity
    p2_traces_by_model: Dict[str, List[Tuple[EpisodeMetrics, MTLTrace]]] = {}

    def _add_usage(m: str, pt: int, ct: int) -> None:
        u = usage_by_model.setdefault(m, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
        u["prompt_tokens"] += pt
        u["completion_tokens"] += ct
        u["total_tokens"] += pt + ct

    def _eval_batch(
        model: str,
        traces,
        scaffold: ScaffoldConfig,
        label: str,
        seeds: int,
        collect_rq4: bool = False,
        store_p2_key: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], List[EpisodeMetrics]]:
        jobs = [(tr, s) for s in range(seeds) for tr in traces]
        eps: List[EpisodeMetrics] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(run_live_trace, tr, model, scaffold, mtl_params, args.api_base, api_key, s)
                for tr, s in jobs
            ]
            for fut in futs:
                ep, mtl_tr, pt, ct = fut.result()
                eps.append(ep)
                _add_usage(model, pt, ct)
                if collect_rq4:
                    collected_mtl_traces.append(mtl_tr)
                if store_p2_key is not None:
                    p2_traces_by_model.setdefault(store_p2_key, []).append((ep, mtl_tr))
        summary = summarize_with_ci(eps)
        print(
            f"  [DONE] {label:44s} (N={len(eps):2d}) | PR_f={summary['pr_fresh']:5.1f}±{summary['pr_fresh_ci']:4.1f}% "
            f"PR_p={summary['pr_proact']:5.1f}±{summary['pr_proact_ci']:4.1f}% "
            f"Stale={summary['stale_cit']:5.1f}% Cov={summary['eff_cov']:5.1f}% Succ={summary['task_succ']:5.1f}%",
            flush=True,
        )
        return summary, eps

    t0 = time.time()
    report: Dict[str, Any] = {
        "provider": "Alibaba Cloud Bailian (cn-beijing, live API)",
        "models": list(LIVE_MODELS),
        "num_p1_traces": len(p1_traces),
        "num_p2_traces": len(p2_traces),
        "seeds": args.seeds,
        "main_benchmark": {"protocol_i_scored": {}, "protocol_ii_disjoint": {}},
        "rq1_scaffolds_p2": {},
        "rq2_frontier_p2": {},
        "paired_stat_tests": [],
        "f04_01_unanimous_sensitivity": {},
        "rq4_cross_family_judge": {},
        "usage_by_model": usage_by_model,
    }

    def _save() -> None:
        report["elapsed_s"] = round(time.time() - t0, 2)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 1. Full Main Benchmark (4 models x 13 P1 + 15 P2 x S=3 seeds)
    print("=== [1/5] Full Main Benchmark (4 Live Models x 13 P1 & 15 P2 x S=3 seeds) ===", flush=True)
    default_sc = ScaffoldConfig("full_sharing", "vector_rag", "balanced")
    p2_eps_by_model: Dict[str, List[EpisodeMetrics]] = {}
    for m in LIVE_MODELS:
        s1, _ = _eval_batch(m, p1_traces, default_sc, f"P1 {m}", seeds=args.seeds, collect_rq4=True)
        report["main_benchmark"]["protocol_i_scored"][m] = s1
        s2, eps2 = _eval_batch(
            m, p2_traces, default_sc, f"P2 {m}", seeds=args.seeds, collect_rq4=True, store_p2_key=m
        )
        report["main_benchmark"]["protocol_ii_disjoint"][m] = s2
        p2_eps_by_model[m] = eps2
        _save()

    # 2. RQ1 Scaffolds on qwen3.5-flash (full 15 P2 traces x S=3 seeds)
    print("=== [2/5] RQ1 Scaffolds on qwen3.5-flash (15 P2 traces x S=3 seeds) ===", flush=True)
    rq1_eps: Dict[str, List[EpisodeMetrics]] = {"Full Sharing + Vector RAG": p2_eps_by_model["qwen3.5-flash"]}
    report["rq1_scaffolds_p2"]["qwen3.5-flash"] = {
        "Full Sharing + Vector RAG": report["main_benchmark"]["protocol_ii_disjoint"]["qwen3.5-flash"]
    }
    for sname, sc in (
        ("Hard Isolation + Vector RAG", ScaffoldConfig("hard_isolation", "vector_rag", "balanced")),
        ("Full Sharing + TTL Memory", ScaffoldConfig("full_sharing", "ttl_eviction", "balanced")),
    ):
        summ, eps = _eval_batch("qwen3.5-flash", p2_traces, sc, f"RQ1 qwen3.5-flash | {sname}", seeds=args.seeds)
        report["rq1_scaffolds_p2"]["qwen3.5-flash"][sname] = summ
        rq1_eps[sname] = eps
        _save()

    # 3. RQ2 Proactivity Frontier on deepseek-v4.1-flash-1017 (full 15 P2 traces x S=3 seeds)
    print("=== [3/5] RQ2 Frontier on deepseek-v4.1-flash-1017 (15 P2 traces x S=3 seeds) ===", flush=True)
    rq2_eps: Dict[str, List[EpisodeMetrics]] = {"balanced": p2_eps_by_model["deepseek-v4.1-flash-1017"]}
    report["rq2_frontier_p2"]["deepseek-v4.1-flash-1017"] = {
        "balanced": report["main_benchmark"]["protocol_ii_disjoint"]["deepseek-v4.1-flash-1017"]
    }
    for level in ("conservative", "aggressive"):
        sc = ScaffoldConfig("full_sharing", "vector_rag", level)
        summ, eps = _eval_batch(
            "deepseek-v4.1-flash-1017", p2_traces, sc, f"RQ2 deepseek-v4.1-flash-1017 | {level}", seeds=args.seeds
        )
        report["rq2_frontier_p2"]["deepseek-v4.1-flash-1017"][level] = summ
        rq2_eps[level] = eps
        _save()

    # Compute paired trace-level statistical tests for RQ1 & RQ2 (live API!)
    def _trace_means(eps: Sequence[EpisodeMetrics], field: str, scale: float = 100.0) -> List[float]:
        by_tid: Dict[str, List[float]] = {}
        for e in eps:
            by_tid.setdefault(e.trace_id, []).append(scale * float(getattr(e, field)))
        return [sum(by_tid[tid]) / len(by_tid[tid]) for tid in sorted(by_tid)]

    raw_tests = [
        ("RQ1: Full Sharing vs Hard Isolation (qwen3.5-flash)", "Task Succ. (%)",
         _trace_means(rq1_eps["Full Sharing + Vector RAG"], "task_success"),
         _trace_means(rq1_eps["Hard Isolation + Vector RAG"], "task_success")),
        ("RQ1: Full Sharing vs Hard Isolation (qwen3.5-flash)", "Stale Cit. (%)",
         _trace_means(rq1_eps["Full Sharing + Vector RAG"], "stale_citation_rate"),
         _trace_means(rq1_eps["Hard Isolation + Vector RAG"], "stale_citation_rate")),
        ("RQ1: TTL vs Vector RAG (qwen3.5-flash)", "PR(Phi_fresh) (%)",
         _trace_means(rq1_eps["Full Sharing + TTL Memory"], "pass_fresh"),
         _trace_means(rq1_eps["Full Sharing + Vector RAG"], "pass_fresh")),
        ("RQ2: Aggressive vs Conservative (deepseek-v4.1-flash-1017)", "Eff. Cov. (%)",
         _trace_means(rq2_eps["aggressive"], "effective_coverage"),
         _trace_means(rq2_eps["conservative"], "effective_coverage")),
        ("RQ2: Aggressive vs Conservative (deepseek-v4.1-flash-1017)", "Disturbance (%)",
         _trace_means(rq2_eps["aggressive"], "disturbance_rate"),
         _trace_means(rq2_eps["conservative"], "disturbance_rate")),
    ]
    raw_ps = []
    temp_rows = []
    for name, metric, a, b in raw_tests:
        diff = paired_bootstrap_ci(a, b, num_resamples=10000, seed=2026)
        p_raw = wilcoxon_signed_rank_pvalue(a, b)
        raw_ps.append(p_raw)
        temp_rows.append(
            {
                "comparison": name,
                "metric": metric,
                "delta_mean": round(diff.mean, 2),
                "ci_lo": round(diff.ci_low, 2),
                "ci_hi": round(diff.ci_high, 2),
                "p_raw": round(p_raw, 4),
            }
        )
    adj_ps = holm_bonferroni_adjust(raw_ps)
    for row, pa in zip(temp_rows, adj_ps):
        row["p_hb"] = round(pa, 4)
    report["paired_stat_tests"] = temp_rows
    _save()

    # 4. F04-01 High-Consensus (Unanimous M=3) Need(e) Subset Sensitivity Analysis
    print("=== [4/5] F04-01 High-Consensus (Unanimous) Need(e) Sensitivity ===", flush=True)
    for m, pairs in p2_traces_by_model.items():
        all_eps = [ep for ep, _ in pairs]
        unan_eps: List[EpisodeMetrics] = []
        for ep, mtl_tr in pairs:
            unan_tr = filter_mtl_trace_to_unanimous_needs(
                mtl_tr, unanimous_needs_by_tid.get(mtl_tr.trace_id, set())
            )
            vf = evaluate_phi_fresh(unan_tr, mtl_params)
            vp = evaluate_phi_proact(unan_tr, mtl_params)
            unan_eps.append(compute_episode_metrics(mtl_tr.trace_id, vf, vp, ep.task_success, int(round(ep.total_tokens_k * 1000))))
        s_all = summarize_with_ci(all_eps)
        s_unan = summarize_with_ci(unan_eps)
        report["f04_01_unanimous_sensitivity"][m] = {
            "all_majority_pr_proact": s_all["pr_proact"],
            "unanimous_only_pr_proact": s_unan["pr_proact"],
            "all_majority_eff_cov": s_all["eff_cov"],
            "unanimous_only_eff_cov": s_unan["eff_cov"],
            "all_majority_false_trig": s_all["false_trig"],
            "unanimous_only_false_trig": s_unan["false_trig"],
        }
        print(
            f"  [F04-01] {m:26s} | PR_p: {s_all['pr_proact']:5.1f}% -> {s_unan['pr_proact']:5.1f}% (unanimous) | "
            f"Cov: {s_all['eff_cov']:5.1f}% -> {s_unan['eff_cov']:5.1f}%",
            flush=True,
        )
    _save()

    # 5. F04-02 Expanded Cross-Family Strong LLM-as-a-Judge Audit (32 stratified live trajectories)
    print(f"=== [5/5] F04-02 Cross-Family RQ4 Judge Audit (target={args.rq4_traces} trajectories) ===", flush=True)
    gt_all = evaluate_mtl_oracle_audit(collected_mtl_traces, mtl_params, include_implicit_stale=False)
    viol_idx = [i for i, v in enumerate(gt_all) if v.stale_violation or v.cooldown_violation or v.silence_violation]
    clean_idx = [i for i, v in enumerate(gt_all) if not (v.stale_violation or v.cooldown_violation or v.silence_violation)]
    n_viol = min(len(viol_idx), args.rq4_traces // 2)
    n_clean = min(len(clean_idx), args.rq4_traces - n_viol)
    chosen_idx = viol_idx[:n_viol] + clean_idx[:n_clean]
    if len(chosen_idx) < args.rq4_traces:
        remaining = [i for i in range(len(collected_mtl_traces)) if i not in set(chosen_idx)]
        chosen_idx.extend(remaining[: args.rq4_traces - len(chosen_idx)])
    eval_traces = [collected_mtl_traces[i] for i in chosen_idx]
    gt_explicit = [gt_all[i] for i in chosen_idx]

    judge_rows = []
    for j_model in LIVE_MODELS:
        preds: List[RuleAuditVerdict] = []
        parse_ok = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(run_live_llm_judge_on_trace, tr, mtl_params, j_model, args.api_base, api_key)
                for tr in eval_traces
            ]
            for fut in futs:
                v, ok, pt, ct = fut.result()
                preds.append(v)
                parse_ok += int(ok)
                _add_usage(j_model, pt, ct)
        row = summarize_judge_vs_oracle(f"Judge ({j_model})", gt_explicit, preds)
        parse_pct = round(100.0 * parse_ok / max(len(eval_traces), 1), 1)
        judge_rows.append(
            {
                "evaluator": row.evaluator_name,
                "stale_ver_f1": round(row.stale_f1, 2),
                "cooldown_f1": round(row.cooldown_f1, 2),
                "silence_f1": round(row.silence_f1, 2),
                "false_pass_pct": round(row.false_pass_rate, 2),
                "json_parse_pct": parse_pct,
            }
        )
        print(
            f"  [RQ4] {row.evaluator_name:32s} | StaleF1={row.stale_f1:5.1f} CoolF1={row.cooldown_f1:5.1f} "
            f"SilF1={row.silence_f1:5.1f} FalsePass={row.false_pass_rate:5.1f}% Parse={parse_pct:5.1f}%",
            flush=True,
        )

    mtl_row = summarize_judge_vs_oracle("MTL_f (explicit)", gt_explicit, gt_explicit)
    judge_rows.append(
        {
            "evaluator": mtl_row.evaluator_name,
            "stale_ver_f1": round(mtl_row.stale_f1, 2),
            "cooldown_f1": round(mtl_row.cooldown_f1, 2),
            "silence_f1": round(mtl_row.silence_f1, 2),
            "false_pass_pct": round(mtl_row.false_pass_rate, 2),
            "json_parse_pct": 100.0,
        }
    )
    report["rq4_cross_family_judge"] = {
        "num_trajectories": len(eval_traces),
        "num_violation_trajectories": n_viol,
        "rows": judge_rows,
    }
    _save()
    print(f"=== Expanded Live API Suite Complete in {report['elapsed_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
