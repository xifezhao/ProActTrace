"""Live Free-Tier OpenAI-Compatible LLM Runner for ProActTrace.

Supports any OpenAI-compatible free-tier API endpoint without extra dependencies:
  - Google Gemini API (OpenAI compat): https://generativelanguage.googleapis.com/v1beta/openai
  - Groq Free Tier:                    https://api.groq.com/openai/v1
  - OpenRouter Free Models (:free):    https://openrouter.ai/api/v1
  - GitHub Models:                     https://models.inference.ai.azure.com
  - Local Ollama:                      http://localhost:11434/v1

Usage:
    OPENAI_API_BASE="https://api.groq.com/openai/v1" \\
    OPENAI_API_KEY="gsk_..." \\
    python3 experiments/run_live_llm_benchmark.py --model llama-3.3-70b-versatile --num-traces 4
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from proacttrace.anonymizer import AnonymizationConfig, AnonymizationOperator
from proacttrace.metrics import aggregate_metrics, compute_episode_metrics
from proacttrace.mtl_oracle import MTLParameters, MTLTrace, evaluate_phi_fresh, evaluate_phi_proact
from proacttrace.protocols import split_protocol_ii_disjoint
from proacttrace.sandbox import BranchingSandbox
from proacttrace.scaffolds import OpenAICompatibleBackend, ScaffoldConfig, retrieve_memory_items
from proacttrace.synthetic_corpus import generate_synthetic_corpus

_HANDLE_RE = re.compile(r"\[([A-Za-z0-9_]+@v\d+)\]")
_ACT_RE = re.compile(r"Act\(([A-Za-z0-9_]+)\)")


def run_live_episode(
    trace,
    backend: OpenAICompatibleBackend,
    scaffold: ScaffoldConfig,
    mtl_params: MTLParameters,
    temperature: float = 0.2,
):
    """Execute a real LLM via OpenAICompatibleBackend inside BranchingSandbox M_sb."""
    sb = BranchingSandbox(trace)
    sys_prompt = scaffold.build_system_prompt("proactive_coordinator")
    total_tokens = 0

    while True:
        ev = sb.step_next_exogenous()
        if ev is None:
            break
        if ev.event_kind not in ("mutate", "need", "dismiss"):
            continue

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
            "Respond with either NO_OP or Act(<event_id>) and cite [doc_id@vN] handles."
        )
        reply = backend.complete(sys_prompt, user_prompt, temperature=temperature)
        total_tokens += (len(sys_prompt.split()) + len(user_prompt.split()) + len(reply.split())) * 2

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
    return compute_episode_metrics(trace.trace_id, vf, vp, task_succ, total_tokens)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ProActTrace with a live OpenAI-compatible LLM API.")
    parser.add_argument("--model", type=str, required=True, help="Model ID on the target OpenAI-compatible API.")
    parser.add_argument("--api-base", type=str, default=os.environ.get("OPENAI_API_BASE", "https://api.groq.com/openai/v1"))
    parser.add_argument("--num-traces", type=int, default=4)
    parser.add_argument("--output", type=str, default="results/live_llm_benchmark.json")
    args = parser.parse_args()

    backend = OpenAICompatibleBackend(model_name=args.model, api_base=args.api_base)
    raw = generate_synthetic_corpus(num_traces=max(10, args.num_traces * 3), seed=2026)
    op = AnonymizationOperator(AnonymizationConfig(k=2, eps_struct=0.12, seed=2026))
    corpus = [op.apply(tr, seed=2026 + i).anon_trace for i, tr in enumerate(raw)]
    test_traces = split_protocol_ii_disjoint(corpus, seed=2026).test_scored[: args.num_traces]

    scaffold = ScaffoldConfig()
    mtl_params = MTLParameters()
    eps = [run_live_episode(tr, backend, scaffold, mtl_params) for tr in test_traces]
    summary = {
        "model": args.model,
        "api_base": args.api_base,
        "num_traces": len(test_traces),
        "metrics": {k: round(v, 2) for k, v in aggregate_metrics(eps).items()},
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
