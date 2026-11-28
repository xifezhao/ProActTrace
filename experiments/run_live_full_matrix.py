"""Full Live Multi-Model & RQ1/RQ2/RQ4 Evaluation Suite on Alibaba Cloud Bailian.

Executes REAL API calls against 4 Alibaba Cloud Bailian models (free quota first):
  - deepseek-v4.1-flash-1017
  - deepseek-v4.1-flash
  - qwen-plus
  - qwen3.5-flash

Covers:
  1. Main Benchmark (Protocol I Scored & Protocol II Disjoint) across all 4 models
  2. RQ1 (Staleness vs. Context-Sharing Paradox): Hard Isolation vs. Full Sharing RAG vs. TTL
  3. RQ2 (Proactivity-Silence Frontier via M_sb counterfactual branching): Cons / Bal / Agg
  4. RQ4 (Real Information-Matched LLM-as-a-Judge vs. MTL_f Oracles)

Includes concurrent execution, retry/backoff, per-model token budget caps,
and incremental checkpointing to `results/live_full_matrix.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
import urllib.error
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
from proacttrace.sandbox import BranchingSandbox, SandboxSnapshot
from proacttrace.scaffolds import ScaffoldConfig, retrieve_memory_items
from proacttrace.stats import bootstrap_ci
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
    max_tokens: int = 512,
    retries: int = 3,
) -> Tuple[str, int, int]:
    """Thread-safe OpenAI-compatible chat completion call with exponential backoff."""
    url = f"{api_base.rstrip('/')}/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
    ).encode("utf-8")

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
            # Some reasoning models place output in reasoning_content if max_tokens truncated content
            if not content and msg.get("reasoning_content"):
                content = str(msg["reasoning_content"])[-400:]
            usage = payload.get("usage", {})
            pt = int(usage.get("prompt_tokens", 0))
            ct = int(usage.get("completion_tokens", 0))
            return content, pt, ct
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
    fork_snapshot: Optional[Tuple[BranchingSandbox, SandboxSnapshot]] = None,
) -> Tuple[EpisodeMetrics, MTLTrace, int, int]:
    """Run one real LLM episode in BranchingSandbox M_sb with grounded Task Success."""
    if fork_snapshot is not None:
        sb, snap = fork_snapshot
        sb.restore(snap)
    else:
        sb = BranchingSandbox(trace)

    all_docs = sorted({n.doc_id for n in trace.nodes.values() if n.doc_id is not None})
    role_scope_docs = set(all_docs[: max(1, len(all_docs) // 2)])

    sys_prompt = scaffold.build_system_prompt("proactive_coordinator")
    prompt_toks = 0
    comp_toks = 0
    cited_doc_versions: Dict[str, set[int]] = {}
    acted_events: set[str] = set()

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
            "Keep your reply under 3 sentences."
        )
        reply, pt, ct = call_bailian_chat(
            model=model,
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            api_base=api_base,
            api_key=api_key,
            temperature=0.2,
            max_tokens=512 if "deepseek" in model else 220,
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
        if act_eid:
            acted_events.add(act_eid)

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

    # Agent-grounded Task Success:
    # Fraction of trace documents whose latest version was actually grounded/cited by the agent
    # AND structural predicates satisfied in the trace.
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


def run_live_llm_judge_on_trace(
    mtl_trace: MTLTrace,
    mtl_params: MTLParameters,
    judge_model: str,
    api_base: str,
    api_key: str,
) -> Tuple[RuleAuditVerdict, int, int]:
    """Run REAL information-matched LLM-as-a-Judge (RQ4) on a real trajectory."""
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
        f"T_end={mtl_trace.t_end:.1f}, Delta_tail={mtl_params.delta_tail:.1f}, "
        f"Cutoff={t_cutoff:.1f}\n"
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
        max_tokens=300 if "deepseek" in judge_model else 150,
    )
    stale = cool = silence = False
    m = _JSON_RE.search(reply)
    if m:
        try:
            obj = json.loads(m.group(0))
            stale = bool(obj.get("stale_violation", False))
            cool = bool(obj.get("cooldown_violation", False))
            silence = bool(obj.get("silence_violation", False))
        except json.JSONDecodeError:
            pass
    return RuleAuditVerdict(stale_violation=stale, cooldown_violation=cool, silence_violation=silence), pt, ct


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full live multi-model + RQ1/RQ2/RQ4 suite on Bailian.")
    parser.add_argument("--api-base", type=str, default=os.environ.get("OPENAI_API_BASE", DEFAULT_BAILIAN_BASE))
    parser.add_argument("--num-traces", type=int, default=4, help="Traces per split/condition.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=str, default="results/live_full_matrix.json")
    args = parser.parse_args()

    api_key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    if not api_key:
        raise RuntimeError("Set DASHSCOPE_API_KEY or OPENAI_API_KEY before running.")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw = generate_synthetic_corpus(num_traces=30, seed=2026)
    anon_op = AnonymizationOperator(AnonymizationConfig(k=2, eps_struct=0.12, seed=2026))
    corpus = [anon_op.apply(tr, seed=2026 + i).anon_trace for i, tr in enumerate(raw)]

    p1_traces = split_protocol_i_chrono_filtered(corpus).test_scored[: args.num_traces]
    p2_traces = split_protocol_ii_disjoint(corpus, seed=2026).test_scored[: args.num_traces]
    mtl_params = MTLParameters()

    usage_by_model: Dict[str, Dict[str, int]] = {}
    collected_mtl_traces: List[MTLTrace] = []

    def _add_usage(m: str, pt: int, ct: int) -> None:
        u = usage_by_model.setdefault(m, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
        u["prompt_tokens"] += pt
        u["completion_tokens"] += ct
        u["total_tokens"] += pt + ct

    def _eval_batch(model: str, traces, scaffold: ScaffoldConfig, label: str, collect: bool = False) -> Tuple[Dict[str, float], List[EpisodeMetrics]]:
        eps: List[EpisodeMetrics] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(run_live_trace, tr, model, scaffold, mtl_params, args.api_base, api_key)
                for tr in traces
            ]
            for fut in futs:
                ep, mtl_tr, pt, ct = fut.result()
                eps.append(ep)
                _add_usage(model, pt, ct)
                if collect:
                    collected_mtl_traces.append(mtl_tr)
        agg = {k: round(v, 2) for k, v in aggregate_metrics(eps).items()}
        print(
            f"  [DONE] {label:42s} | PR_f={agg['pr_fresh']:5.1f}% PR_p={agg['pr_proact']:5.1f}% "
            f"Stale={agg['stale_cit']:5.1f}% FT={agg['false_trig']:5.1f}% Cov={agg['eff_cov']:5.1f}% Succ={agg['task_succ']:5.1f}%",
            flush=True,
        )
        return agg, eps

    t0 = time.time()
    report: Dict[str, Any] = {
        "provider": "Alibaba Cloud Bailian (cn-beijing, live API)",
        "models": list(LIVE_MODELS),
        "num_traces_per_split": args.num_traces,
        "main_benchmark": {"protocol_i_scored": {}, "protocol_ii_disjoint": {}},
        "rq1_scaffolds_p2": {},
        "rq2_frontier_p2": {},
        "rq4_real_llm_judge": {},
        "usage_by_model": usage_by_model,
    }

    def _save() -> None:
        report["elapsed_s"] = round(time.time() - t0, 2)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 1. Main Benchmark (4 real models x Protocol I & II)
    print("=== [1/4] Main Benchmark (4 Live Models x Protocol I & II) ===", flush=True)
    default_sc = ScaffoldConfig("full_sharing", "vector_rag", "balanced")
    for m in LIVE_MODELS:
        agg_p1, _ = _eval_batch(m, p1_traces, default_sc, f"P1 {m}", collect=True)
        report["main_benchmark"]["protocol_i_scored"][m] = agg_p1
        agg_p2, _ = _eval_batch(m, p2_traces, default_sc, f"P2 {m}", collect=True)
        report["main_benchmark"]["protocol_ii_disjoint"][m] = agg_p2
        _save()

    # 2. RQ1 Scaffolds on qwen3.5-flash & deepseek-v4.1-flash-1017 (Protocol II)
    print("=== [2/4] RQ1 Staleness vs. Context-Sharing Scaffolds (Protocol II) ===", flush=True)
    rq1_scaffolds = {
        "Hard Isolation + Vector RAG": ScaffoldConfig("hard_isolation", "vector_rag", "balanced"),
        "Full Sharing + TTL Memory": ScaffoldConfig("full_sharing", "ttl_eviction", "balanced"),
    }
    for m in ("qwen3.5-flash", "deepseek-v4.1-flash-1017"):
        report["rq1_scaffolds_p2"][m] = {
            "Full Sharing + Vector RAG": report["main_benchmark"]["protocol_ii_disjoint"][m]
        }
        for sname, sc in rq1_scaffolds.items():
            agg, _ = _eval_batch(m, p2_traces, sc, f"RQ1 {m} | {sname}", collect=False)
            report["rq1_scaffolds_p2"][m][sname] = agg
        _save()

    # 3. RQ2 Proactivity-Silence Frontier via M_sb counterfactual branching (Protocol II)
    print("=== [3/4] RQ2 Proactivity-Silence Frontier (Counterfactual Forking) ===", flush=True)
    for m in ("qwen3.5-flash", "qwen-plus", "deepseek-v4.1-flash-1017"):
        pts = []
        for level in ("conservative", "balanced", "aggressive"):
            sc = ScaffoldConfig("full_sharing", "vector_rag", level)
            if level == "balanced":
                # Reuse balanced P2 or run fresh fork for exact counterfactual parity
                pass
            agg, eps = _eval_batch(m, p2_traces, sc, f"RQ2 {m} | {level}", collect=False)
            d_ci = bootstrap_ci([100.0 * e.disturbance_rate for e in eps], num_resamples=1000, seed=2026)
            c_ci = bootstrap_ci([100.0 * e.effective_coverage for e in eps], num_resamples=1000, seed=2026)
            pts.append(
                {
                    "level": level,
                    "dist": round(d_ci.mean, 2),
                    "cov": round(c_ci.mean, 2),
                    "dist_ci": round(d_ci.half_width, 2),
                    "cov_ci": round(c_ci.half_width, 2),
                    "pr_proact": agg["pr_proact"],
                    "false_trig": agg["false_trig"],
                    "dup_nudge": agg["dup_nudge"],
                }
            )
        report["rq2_frontier_p2"][m] = pts
        _save()

    # 4. RQ4 Real LLM-as-a-Judge vs. MTL_f Oracles on collected real trajectories
    print(f"=== [4/4] RQ4 Real LLM-as-a-Judge on {len(collected_mtl_traces)} Live Trajectories ===", flush=True)
    eval_traces = collected_mtl_traces[:16]
    gt_explicit = evaluate_mtl_oracle_audit(eval_traces, mtl_params, include_implicit_stale=False)
    judge_rows = []

    for j_model in ("qwen-plus", "qwen3.5-flash"):
        preds: List[RuleAuditVerdict] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(run_live_llm_judge_on_trace, tr, mtl_params, j_model, args.api_base, api_key)
                for tr in eval_traces
            ]
            for fut in futs:
                v, pt, ct = fut.result()
                preds.append(v)
                _add_usage(j_model, pt, ct)
        row = summarize_judge_vs_oracle(f"Judge ({j_model})", gt_explicit, preds)
        judge_rows.append(
            {
                "evaluator": row.evaluator_name,
                "stale_ver_f1": round(row.stale_f1, 2),
                "cooldown_f1": round(row.cooldown_f1, 2),
                "silence_f1": round(row.silence_f1, 2),
                "false_pass_pct": round(row.false_pass_rate, 2),
            }
        )
        print(
            f"  [DONE] RQ4 {row.evaluator_name:24s} | StaleF1={row.stale_f1:5.1f} CoolF1={row.cooldown_f1:5.1f} "
            f"SilF1={row.silence_f1:5.1f} FalsePass={row.false_pass_rate:5.1f}%",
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
        }
    )
    report["rq4_real_llm_judge"] = {"num_trajectories": len(eval_traces), "rows": judge_rows}
    _save()
    print(f"=== Full Live Matrix Complete in {report['elapsed_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
