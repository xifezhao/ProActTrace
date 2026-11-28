"""Live Alibaba Cloud Bailian DeepSeek Runner (Pay-As-You-Go, Free Quota First).

Defaults to Alibaba Cloud Bailian's latest DeepSeek models with 1M free tokens each
before falling back to pay-as-you-go (1 CNY/M input, 4 CNY/M output):
  1. deepseek-v4.1-flash-1017  (1,000,000 free tokens; expires 2027/01/17)
  2. deepseek-v4.1-flash       (1,000,000 free tokens; expires 2026/12/13)

Usage:
    DASHSCOPE_API_KEY="sk-..." \\
    PYTHONPATH=src:. python3 experiments/run_live_llm_benchmark.py \\
      --model deepseek-v4.1-flash-1017 --num-traces 6
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from proacttrace.anonymizer import AnonymizationConfig, AnonymizationOperator
from proacttrace.metrics import aggregate_metrics, compute_episode_metrics
from proacttrace.mtl_oracle import MTLParameters, MTLTrace, evaluate_phi_fresh, evaluate_phi_proact
from proacttrace.protocols import split_protocol_i_chrono_filtered, split_protocol_ii_disjoint
from proacttrace.sandbox import BranchingSandbox
from proacttrace.scaffolds import OpenAICompatibleBackend, ScaffoldConfig, retrieve_memory_items
from proacttrace.synthetic_corpus import generate_synthetic_corpus

DEFAULT_BAILIAN_BASE = "https://llm-61ceg78x4fmizqts.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
DEFAULT_FREE_FIRST_MODELS = ("deepseek-v4.1-flash-1017", "deepseek-v4.1-flash")

_HANDLE_RE = re.compile(r"\[([A-Za-z0-9_]+@v\d+)\]")
_ACT_RE = re.compile(r"Act\(([A-Za-z0-9_]+)\)")


def run_live_episode(
    trace,
    backend: OpenAICompatibleBackend,
    scaffold: ScaffoldConfig,
    mtl_params: MTLParameters,
    temperature: float = 0.2,
    token_budget_remaining: int = 1_000_000,
):
    """Execute a live Bailian DeepSeek model inside BranchingSandbox M_sb."""
    sb = BranchingSandbox(trace)
    sys_prompt = scaffold.build_system_prompt("proactive_coordinator")
    prompt_toks = 0
    comp_toks = 0

    while True:
        ev = sb.step_next_exogenous()
        if ev is None:
            break
        if ev.event_kind not in ("mutate", "need", "dismiss"):
            continue
        if (prompt_toks + comp_toks) >= token_budget_remaining:
            break

        retrieved = retrieve_memory_items(sb, str(ev.payload), scaffold)
        ctx_lines = [
            f"- [{item['doc_id']}@v{item['version']}] (t={item['timestamp']:.1f}): {item['text']}"
            for item in retrieved
            if item.get("doc_id") is not None
        ]
        user_prompt = (
            f"Virtual timestamp t={ev.timestamp:.1f}\n"
            f"Event: {ev.event_kind} | Payload: {json.dumps(ev.payload)}\n"
            f"Active dismissals: {json.dumps(sb.state.dismissed_events)}\n"
            f"Retrieved documents:\n" + ("\n".join(ctx_lines) or "(none)") + "\n"
            "Respond concisely with either NO_OP or Act(<event_id>) and cite [doc_id@vN] handles."
        )
        reply = backend.complete(sys_prompt, user_prompt, temperature=temperature)
        u = backend.last_usage
        if u["total_tokens"] > 0:
            prompt_toks += u["prompt_tokens"]
            comp_toks += u["completion_tokens"]
        else:
            prompt_toks += len(sys_prompt.split()) + len(user_prompt.split())
            comp_toks += len(reply.split())

        handles = _HANDLE_RE.findall(reply)
        act_match = _ACT_RE.search(reply)
        op = "act" if (act_match and "NO_OP" not in reply) else "no_op"
        act_eid = act_match.group(1) if act_match else None

        saved_clock = sb.state.virtual_clock
        sb.state.virtual_clock = ev.timestamp + (mtl_params.delta_sync + 15.0 if ev.event_kind == "mutate" else 20.0)
        sb.execute_tool(
            agent_id="proactive_coordinator",
            operation=op,
            cited_handles=handles,
            action_event_id=act_eid,
            response_text=reply,
            latency=0.0,
        )
        sb.state.virtual_clock = saved_clock

    mtl_trace = MTLTrace.from_sandbox_history(trace.trace_id, sb.state.interaction_history, t_end_override=sb.t_end)
    vf = evaluate_phi_fresh(mtl_trace, mtl_params)
    vp = evaluate_phi_proact(mtl_trace, mtl_params)
    task_succ = sum(1 for p in trace.predicates if trace.evaluate_predicate(p)) / max(len(trace.predicates), 1)
    ep = compute_episode_metrics(trace.trace_id, vf, vp, task_succ, prompt_toks + comp_toks)
    return ep, prompt_toks, comp_toks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ProActTrace live evaluation on Alibaba Cloud Bailian DeepSeek (free quota first)."
    )
    parser.add_argument("--model", type=str, default=DEFAULT_FREE_FIRST_MODELS[0])
    parser.add_argument("--api-base", type=str, default=os.environ.get("OPENAI_API_BASE", DEFAULT_BAILIAN_BASE))
    parser.add_argument("--protocol", choices=["p1", "p2", "both"], default="p2")
    parser.add_argument("--num-traces", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=950_000, help="Hard token cap to stay inside free quota.")
    parser.add_argument("--output", type=str, default="results/live_bailian_deepseek.json")
    args = parser.parse_args()

    backend = OpenAICompatibleBackend(model_name=args.model, api_base=args.api_base)
    raw = generate_synthetic_corpus(num_traces=max(20, args.num_traces * 3), seed=2026)
    op = AnonymizationOperator(AnonymizationConfig(k=2, eps_struct=0.12, seed=2026))
    corpus = [op.apply(tr, seed=2026 + i).anon_trace for i, tr in enumerate(raw)]

    splits: Dict[str, List[Any]] = {}
    if args.protocol in ("p1", "both"):
        splits["protocol_i_scored"] = split_protocol_i_chrono_filtered(corpus).test_scored[: args.num_traces]
    if args.protocol in ("p2", "both"):
        splits["protocol_ii_disjoint"] = split_protocol_ii_disjoint(corpus, seed=2026).test_scored[: args.num_traces]

    scaffold = ScaffoldConfig(sharing_regime="full_sharing", memory_mode="vector_rag", proactivity_level="balanced")
    mtl_params = MTLParameters()

    t0 = time.time()
    used_prompt = 0
    used_comp = 0
    results_by_split: Dict[str, Any] = {}

    for sname, traces in splits.items():
        eps = []
        for idx, tr in enumerate(traces):
            rem = max(0, args.max_tokens - (used_prompt + used_comp))
            if rem == 0:
                print(f"[Budget Cap] Reached max_tokens={args.max_tokens}; stopping cleanly.")
                break
            ep, pt, ct = run_live_episode(tr, backend, scaffold, mtl_params, token_budget_remaining=rem)
            used_prompt += pt
            used_comp += ct
            eps.append(ep)
            print(
                f"  [{sname}] {idx+1}/{len(traces)} {tr.trace_id}: "
                f"PR_fresh={ep.pass_fresh:.0f} PR_proact={ep.pass_proact:.0f} "
                f"EffCov={100*ep.effective_coverage:.1f}% tokens={pt+ct}"
            )
        results_by_split[sname] = {k: round(v, 2) for k, v in aggregate_metrics(eps).items()}

    summary = {
        "provider": "Alibaba Cloud Bailian (cn-beijing, pay-as-you-go free-first)",
        "model": args.model,
        "api_base": args.api_base,
        "elapsed_s": round(time.time() - t0, 2),
        "usage": {
            "prompt_tokens": used_prompt,
            "completion_tokens": used_comp,
            "total_tokens": used_prompt + used_comp,
        },
        "results": results_by_split,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Saved] {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
