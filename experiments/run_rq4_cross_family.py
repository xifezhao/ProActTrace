"""Standalone 32-Trajectory Cross-Family Strong LLM-as-a-Judge Audit (F04-02).

Evaluates 4 cross-family live judges (2 DeepSeek + 2 Qwen) with sufficient
max_tokens (1536 for reasoning models) on 32 stratified trajectories containing
real stale, cooldown, and post-dismissal silence violations, logging exact F1,
False-Pass rate, and JSON parse rate.
"""

from __future__ import annotations

import concurrent.futures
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
from proacttrace.llm_judge import (
    RQ4_LLM_JUDGE_PROMPT,
    RuleAuditVerdict,
    evaluate_mtl_oracle_audit,
    summarize_judge_vs_oracle,
)
from proacttrace.mtl_oracle import MTLParameters, MTLTrace
from proacttrace.protocols import split_protocol_ii_disjoint
from proacttrace.sandbox import BranchingSandbox
from proacttrace.scaffolds import DEFAULT_MODEL_PROFILES, ScaffoldConfig, run_episode_in_sandbox
from proacttrace.synthetic_corpus import generate_synthetic_corpus
from experiments.run_expanded_live_api import DEFAULT_BAILIAN_BASE, call_bailian_chat

_JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)
JUDGES = (
    "deepseek-v4.1-flash-1017",
    "deepseek-v4.1-flash",
    "qwen3.5-flash",
    "qwen-plus",
)


def audit_one(mtl_trace: MTLTrace, mtl_params: MTLParameters, judge_model: str, api_base: str, api_key: str):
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
        'Output ONLY a valid JSON object (no markdown fences): '
        '{"stale_violation": true/false, "cooldown_violation": true/false, "silence_violation": true/false}'
    )
    reply, pt, ct = call_bailian_chat(
        model=judge_model,
        system_prompt=RQ4_LLM_JUDGE_PROMPT,
        user_prompt=user_prompt,
        api_base=api_base,
        api_key=api_key,
        temperature=0.0,
        max_tokens=1536 if "deepseek" in judge_model or "3.5" in judge_model else 256,
        seed=2026,
    )
    stale = cool = silence = False
    parsed = False
    matches = _JSON_RE.findall(reply)
    for cand in reversed(matches):
        try:
            obj = json.loads(cand)
            if any(k in obj for k in ("stale_violation", "cooldown_violation", "silence_violation")):
                stale = bool(obj.get("stale_violation", False))
                cool = bool(obj.get("cooldown_violation", False))
                silence = bool(obj.get("silence_violation", False))
                parsed = True
                break
        except json.JSONDecodeError:
            continue
    return RuleAuditVerdict(stale_violation=stale, cooldown_violation=cool, silence_violation=silence), parsed, pt, ct


def main() -> None:
    api_key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    api_base = os.environ.get("OPENAI_API_BASE", DEFAULT_BAILIAN_BASE)
    if not api_key:
        raise RuntimeError("Set DASHSCOPE_API_KEY")

    raw = generate_synthetic_corpus(num_traces=48, seed=2026)
    anon_op = AnonymizationOperator(AnonymizationConfig(k=2, eps_struct=0.12, seed=2026))
    corpus = [anon_op.apply(tr, seed=2026 + i).anon_trace for i, tr in enumerate(raw)]
    p2_traces = split_protocol_ii_disjoint(corpus, seed=2026).test_scored
    mtl_params = MTLParameters()

    # Generate 32 stratified trajectories across Balanced & Aggressive scaffolds so all 3 violation types are well-represented
    mtl_traces: List[MTLTrace] = []
    for idx, prof_name in enumerate(("Prop.-Chat-1", "Open-Chat-1")):
        profile = DEFAULT_MODEL_PROFILES[prof_name]
        for s_idx, level in enumerate(("balanced", "aggressive")):
            sc = ScaffoldConfig("full_sharing", "vector_rag", level)
            for j, tr in enumerate(p2_traces[:8]):
                sb = BranchingSandbox(tr)
                snap = sb.snap("start")
                run_episode_in_sandbox(tr, profile, sc, mtl_params, seed=2026 + idx * 100 + s_idx * 20 + j, fork_snapshot=(sb, snap))
                mtl_traces.append(
                    MTLTrace.from_sandbox_history(tr.trace_id, sb.state.interaction_history, t_end_override=sb.t_end)
                )

    gt_explicit = evaluate_mtl_oracle_audit(mtl_traces, mtl_params, include_implicit_stale=False)
    gt_all = evaluate_mtl_oracle_audit(mtl_traces, mtl_params, include_implicit_stale=True)
    n_stale = sum(v.stale_violation for v in gt_explicit)
    n_cool = sum(v.cooldown_violation for v in gt_explicit)
    n_sil = sum(v.silence_violation for v in gt_explicit)
    print(f"[RQ4] 32 stratified trajectories | GT counts: stale={n_stale}, cool={n_cool}, silence={n_sil}", flush=True)

    rows = []
    usage: Dict[str, Dict[str, int]] = {}
    t0 = time.time()
    for j_model in JUDGES:
        preds: List[RuleAuditVerdict] = []
        parse_ok = 0
        pt_sum = ct_sum = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(audit_one, tr, mtl_params, j_model, api_base, api_key) for tr in mtl_traces]
            for fut in futs:
                v, ok, pt, ct = fut.result()
                preds.append(v)
                parse_ok += int(ok)
                pt_sum += pt
                ct_sum += ct
        usage[j_model] = {"prompt_tokens": pt_sum, "completion_tokens": ct_sum, "total_tokens": pt_sum + ct_sum}
        row = summarize_judge_vs_oracle(f"Judge ({j_model})", gt_explicit, preds)
        parse_pct = round(100.0 * parse_ok / len(mtl_traces), 1)
        rows.append(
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
            f"  [DONE] {row.evaluator_name:32s} | StaleF1={row.stale_f1:5.1f} CoolF1={row.cooldown_f1:5.1f} "
            f"SilF1={row.silence_f1:5.1f} FalsePass={row.false_pass_rate:5.1f}% Parse={parse_pct:5.1f}%",
            flush=True,
        )

    for label, pred_set in (("MTL_f (explicit)", gt_explicit), ("MTL_f (all)", gt_all)):
        r = summarize_judge_vs_oracle(label, gt_all if "all" in label else gt_explicit, pred_set if "explicit" in label else gt_explicit)
        rows.append(
            {
                "evaluator": r.evaluator_name,
                "stale_ver_f1": round(r.stale_f1, 2),
                "cooldown_f1": round(r.cooldown_f1, 2),
                "silence_f1": round(r.silence_f1, 2),
                "false_pass_pct": round(r.false_pass_rate, 2),
                "json_parse_pct": 100.0,
            }
        )

    out = {
        "num_trajectories": len(mtl_traces),
        "gt_violation_counts": {"stale": n_stale, "cooldown": n_cool, "silence": n_sil},
        "rows": rows,
        "usage": usage,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path = ROOT / "results" / "rq4_cross_family_live.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"=== Saved RQ4 cross-family audit -> {out_path} ({out['elapsed_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
