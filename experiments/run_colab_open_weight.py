"""Open-Weight LLM Baselines on Google Colab GPU (F01-01, F05-01, F04-01).

Executed inside a Google Colab GPU runtime via `colab exec -s proacttrace-gpu -f ...`.
Evaluates 2 non-gated HuggingFace open-weight models with disclosed parameter counts
and exact HF commit hashes across the full Protocol I Test-Scored (13 traces) and
Protocol II Test (15 traces) splits with S=3 seeds, plus F04-01 unanimous-consensus
Need(e) sensitivity analysis.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

WORK = Path("/content/ProActTrace")
BUNDLE = Path("/content/proacttrace_bundle.tar.gz")
OUT_JSON = Path("/content/open_weight_results.json")

WORK.mkdir(parents=True, exist_ok=True)
if BUNDLE.exists():
    with tarfile.open(BUNDLE, "r:gz") as tf:
        tf.extractall(WORK)

sys.path.insert(0, str(WORK / "src"))
sys.path.insert(0, str(WORK))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from proacttrace.anonymizer import AnonymizationConfig, AnonymizationOperator
from proacttrace.metrics import EpisodeMetrics, aggregate_metrics, compute_episode_metrics
from proacttrace.mtl_oracle import MTLParameters, MTLTrace, MTLTraceEvent, evaluate_phi_fresh, evaluate_phi_proact
from proacttrace.protocols import split_protocol_i_chrono_filtered, split_protocol_ii_disjoint
from proacttrace.sandbox import BranchingSandbox
from proacttrace.scaffolds import ScaffoldConfig, retrieve_memory_items
from proacttrace.stats import bootstrap_ci
from proacttrace.synthetic_corpus import generate_synthetic_corpus

OPEN_MODELS = (
    ("Qwen/Qwen2.5-3B-Instruct", "3.09B", "Open Chat"),
    ("Qwen/Qwen2.5-1.5B-Instruct", "1.54B", "Open Chat-Small"),
)
SEEDS = 3

_HANDLE_RE = re.compile(r"\[?([A-Za-z0-9_]+@v\d+)\]?")
_ACT_RE = re.compile(r"Act\(([A-Za-z0-9_]+)\)")


def summarize_with_ci(eps: Sequence[EpisodeMetrics], seed: int = 2026) -> Dict[str, Any]:
    agg = aggregate_metrics(eps)
    out: Dict[str, Any] = {"n_episodes": len(eps)}
    for key, val in agg.items():
        out[key] = round(val, 2)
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


def filter_mtl_trace_to_unanimous_needs(mtl_trace: MTLTrace, unanimous_eids: set[str]) -> MTLTrace:
    new_events = []
    for ev in mtl_trace.events:
        new_events.append(
            MTLTraceEvent(
                timestamp=ev.timestamp,
                mutations=list(ev.mutations),
                citations=list(ev.citations),
                needs=[e for e in ev.needs if e in unanimous_eids],
                acts=list(ev.acts),
                dismissals=list(ev.dismissals),
                implicit_stale_citations=list(ev.implicit_stale_citations),
            )
        )
    return MTLTrace(trace_id=mtl_trace.trace_id, events=new_events)


def run_open_weight_trace(
    trace,
    tokenizer,
    model,
    scaffold: ScaffoldConfig,
    mtl_params: MTLParameters,
    seed: int,
) -> Tuple[EpisodeMetrics, MTLTrace, int, int]:
    torch.manual_seed(2026 + seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2026 + seed)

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
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        pt = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=96,
                do_sample=True,
                temperature=0.2,
                top_p=0.95,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out_ids[0][pt:]
        ct = int(gen_ids.shape[0])
        reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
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


def main() -> None:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[Colab GPU] Device={gpu_name} | CUDA={torch.cuda.is_available()}", flush=True)

    raw = generate_synthetic_corpus(num_traces=48, seed=2026)
    anon_op = AnonymizationOperator(AnonymizationConfig(k=2, eps_struct=0.12, seed=2026))
    corpus = [anon_op.apply(tr, seed=2026 + i).anon_trace for i, tr in enumerate(raw)]

    p1_traces = split_protocol_i_chrono_filtered(corpus).test_scored
    p2_traces = split_protocol_ii_disjoint(corpus, seed=2026).test_scored
    unanimous_needs_by_tid = {
        tr.trace_id: {
            ann.event_id
            for ann in tr.annotations
            if ann.label == 1 and ann.rater_votes and len(set(ann.rater_votes)) == 1
        }
        for tr in corpus
    }

    mtl_params = MTLParameters()
    scaffold = ScaffoldConfig("full_sharing", "vector_rag", "balanced")

    t0 = time.time()
    report: Dict[str, Any] = {
        "hardware": gpu_name,
        "seeds": SEEDS,
        "num_p1_traces": len(p1_traces),
        "num_p2_traces": len(p2_traces),
        "models": {},
        "protocol_i_scored": {},
        "protocol_ii_disjoint": {},
        "f04_01_unanimous_sensitivity": {},
    }

    for model_id, params_str, category in OPEN_MODELS:
        mt0 = time.time()
        print(f"[Colab GPU] Loading {model_id} ({params_str})...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        model.eval()
        commit_hash = getattr(model.config, "_commit_hash", "unknown") or "unknown"
        total_pt = 0
        total_ct = 0

        # Protocol I Scored
        p1_eps: List[EpisodeMetrics] = []
        for s in range(SEEDS):
            for tr in p1_traces:
                ep, _, pt, ct = run_open_weight_trace(tr, tokenizer, model, scaffold, mtl_params, s)
                p1_eps.append(ep)
                total_pt += pt
                total_ct += ct
        s1 = summarize_with_ci(p1_eps)
        report["protocol_i_scored"][model_id] = s1
        print(
            f"  [DONE] P1 {model_id:30s} | PR_f={s1['pr_fresh']:5.1f}±{s1['pr_fresh_ci']:4.1f}% "
            f"PR_p={s1['pr_proact']:5.1f}±{s1['pr_proact_ci']:4.1f}% Succ={s1['task_succ']:5.1f}%",
            flush=True,
        )

        # Protocol II Disjoint + F04-01 unanimous sensitivity
        p2_eps: List[EpisodeMetrics] = []
        p2_unan_eps: List[EpisodeMetrics] = []
        for s in range(SEEDS):
            for tr in p2_traces:
                ep, mtl_tr, pt, ct = run_open_weight_trace(tr, tokenizer, model, scaffold, mtl_params, s)
                p2_eps.append(ep)
                total_pt += pt
                total_ct += ct
                unan_tr = filter_mtl_trace_to_unanimous_needs(
                    mtl_tr, unanimous_needs_by_tid.get(mtl_tr.trace_id, set())
                )
                vf = evaluate_phi_fresh(unan_tr, mtl_params)
                vp = evaluate_phi_proact(unan_tr, mtl_params)
                p2_unan_eps.append(
                    compute_episode_metrics(mtl_tr.trace_id, vf, vp, ep.task_success, int(round(ep.total_tokens_k * 1000)))
                )
        s2 = summarize_with_ci(p2_eps)
        s2_unan = summarize_with_ci(p2_unan_eps)
        report["protocol_ii_disjoint"][model_id] = s2
        report["f04_01_unanimous_sensitivity"][model_id] = {
            "all_majority_pr_proact": s2["pr_proact"],
            "unanimous_only_pr_proact": s2_unan["pr_proact"],
            "all_majority_eff_cov": s2["eff_cov"],
            "unanimous_only_eff_cov": s2_unan["eff_cov"],
            "all_majority_false_trig": s2["false_trig"],
            "unanimous_only_false_trig": s2_unan["false_trig"],
        }
        gpu_h = round((time.time() - mt0) / 3600.0, 4)
        report["models"][model_id] = {
            "params": params_str,
            "category": category,
            "hf_commit_hash": str(commit_hash)[:12],
            "prompt_tokens": total_pt,
            "completion_tokens": total_ct,
            "total_tokens": total_pt + total_ct,
            "gpu_hours": gpu_h,
        }
        print(
            f"  [DONE] P2 {model_id:30s} | PR_f={s2['pr_fresh']:5.1f}±{s2['pr_fresh_ci']:4.1f}% "
            f"PR_p={s2['pr_proact']:5.1f}±{s2['pr_proact_ci']:4.1f}% (unan={s2_unan['pr_proact']:5.1f}%) "
            f"Succ={s2['task_succ']:5.1f}% | {gpu_h:.3f} GPU-h",
            flush=True,
        )

        # Free VRAM before next model
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    report["total_gpu_hours"] = round((time.time() - t0) / 3600.0, 4)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"=== Open-Weight GPU Eval Complete in {report['total_gpu_hours']:.3f} GPU-h -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
